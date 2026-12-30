"""Compact CPU models for land surface temperature estimation."""
import torch
from torch import nn
from torch.nn import functional as F

# Six continuous fields and fifteen indicators for Fairfax NLCD classes.
C = 21
H = 12
NAMES = ['CNN','LSTM','CNN-LSTM','ConvLSTM','SpatialAttention-LSTM','ResNet-Transformer','GRU']

class ConvSequence(nn.Module):
    """Shared input projection and recurrent 3x3 convolution for four LSTM gates."""
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(C,4*H)
        self.hidden = nn.Conv2d(H,4*H,3,padding=1,bias=False)
    def forward(self,x,valid):
        gate_input = self.input(x)
        h = x.new_zeros(x.size(0),9,H)
        cell = torch.zeros_like(h)
        for step in range(x.size(1)):
            neighbors = self.hidden(h.transpose(1,2).reshape(-1,H,3,3)).flatten(2).transpose(1,2)
            i,f,g,o = (gate_input[:,step]+neighbors).chunk(4,dim=-1)
            use = valid[:,step,None,None]
            c = f.sigmoid()*cell + i.sigmoid()*g.tanh()
            cell = torch.where(use,c,cell)
            h = torch.where(use,o.sigmoid()*cell.tanh(),h)
        return h.mean(1)

class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name = name
        if name in ['CNN','CNN-LSTM']:
            self.conv = nn.Sequential(nn.Conv2d(C,16,3),nn.SiLU(),nn.Flatten())
        if name=='ConvLSTM':
            self.sequence = ConvSequence()
        if name=='SpatialAttention-LSTM':
            self.score = nn.Sequential(nn.Linear(C,12),nn.Tanh(),nn.Linear(12,1))
            self.spatial_bias = nn.Parameter(torch.zeros(1,1,9,1))
        if name=='ResNet-Transformer':
            self.stem = nn.Conv2d(C,H,1)
            self.residual = nn.Sequential(nn.Conv2d(H,H,3,padding=1),nn.SiLU(),nn.Conv2d(H,H,1))
            self.position = nn.Parameter(torch.randn(1,9,H)*.05)
            self.encoder = nn.TransformerEncoderLayer(H,2,24,dropout=0,batch_first=True,
                                                      activation='gelu',norm_first=True)
        if name=='GRU':
            self.gru = nn.GRUCell(C,H)
        if name in ['CNN-LSTM','SpatialAttention-LSTM','LSTM']:
            extra = {'CNN-LSTM':16,'SpatialAttention-LSTM':C,'LSTM':0}[name]
            self.lstm = nn.LSTMCell(C+extra, H)
        hidden = 16 if name=='CNN' else H
        # Every model has the current pixel and coordinates. Patch models also get its neighborhood mean.
        width = C+2+hidden+(0 if name in ('LSTM','GRU') else C)
        self.head = nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,24),
                                  nn.SiLU(),nn.Linear(24,1))
    def forward(self,patch,pixel,valid,xy):
        n,t = pixel.shape[:2]
        current = patch[:,-1].transpose(1,2).reshape(n,C,3,3)
        inputs = [pixel[:,-1],xy]
        if self.name not in ('LSTM','GRU'):
            inputs.append(patch[:,-1].mean(1))
        if self.name=='CNN':
            features = self.conv(current)
        elif self.name=='ResNet-Transformer':
            x = self.stem(current)
            x = (x+self.residual(x)).flatten(2).transpose(1,2)+self.position
            features = self.encoder(x).mean(1)
        elif self.name=='ConvLSTM':
            features = self.sequence(patch,valid)
        else:
            seq = pixel
            if self.name=='CNN-LSTM':
                conv = self.conv(patch.reshape(n*t,9,C).transpose(1,2).reshape(n*t,C,3,3))
                seq = torch.cat([pixel,conv.view(n,t,-1)],-1)
            if self.name=='SpatialAttention-LSTM':
                weights = (self.score(patch)+self.spatial_bias).softmax(2)
                seq = torch.cat([pixel,(weights*patch).sum(2)],-1)
            h = seq.new_zeros(n,H)
            cell = torch.zeros_like(h)
            for j in range(t):
                if self.name=='GRU':
                    h1,c1 = self.gru(seq[:,j],h),cell
                else:
                    h1,c1 = self.lstm(seq[:,j],(h,cell))
                h = torch.where(valid[:,j,None],h1,h)
                cell = torch.where(valid[:,j,None],c1,cell)
            features = h
        return self.head(torch.cat(inputs+[features],1)).squeeze(-1)
