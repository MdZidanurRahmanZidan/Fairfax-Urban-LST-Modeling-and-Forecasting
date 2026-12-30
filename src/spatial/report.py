from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.text.run import Run
d=Document()
s=d.sections[0];s.page_height=Inches(11);s.page_width=Inches(8.5);s.left_margin=s.right_margin=Inches(.9);s.top_margin=s.bottom_margin=Inches(.82)
for k,sz in [('Normal',11.5),('Heading 1',18),('Heading 2',14)]:
 st=d.styles[k];st.font.name='Times New Roman';st.font.size=Pt(sz);st.font.color.rgb=RGBColor.from_string('000000');st.font.bold=k!='Normal'
 for a in list(st.element.rPr.rFonts.attrib):
    if 'theme' in a.lower():del st.element.rPr.rFonts.attrib[a]
 st.paragraph_format.space_after=Pt(5);st.paragraph_format.space_before=Pt(5 if k=='Heading 2' else 0);st.paragraph_format.line_spacing=1.05
def page(n,title):
 p=d.add_heading(title,1);p.paragraph_format.page_break_before=n>1
def say(text):
 p=d.add_paragraph()
 for i,t in enumerate(text.split('*')):p.add_run(t).bold=i%2==1
def h(t):d.add_heading(t,2)
def ref(topic,links,desc):
 p=d.add_paragraph()
 p.add_run(topic+'  ').bold=True
 for i,(label,url) in enumerate(links):
    if i:p.add_run('  ·  ')
    z=E('w:hyperlink');z.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True));rr=E('w:r');z.append(rr);r=Run(rr,p);r.text=label;r.underline=True;r.font.size=Pt(10.5);p._p.append(z)
 p.add_run('\n'+desc)
s.header.paragraphs[0].add_run('FAIRFAX COUNTY     /     SUMMER LAND SURFACE TEMPERATURE').bold=True
p=s.footer.paragraphs[0];p.add_run('Spatial validation     •     Md Zidanur Rahman Zidan                                      ').font.size=Pt(10)
z=E('w:fldSimple');z.set(qn('w:instr'),'PAGE');p._p.append(z)
import pandas as pd
d.core_properties.author='Md Zidanur Rahman Zidan'
d.core_properties.title='How well does summer surface temperature transfer across Fairfax County?'
def table(data,widths):
 t=d.add_table(rows=0,cols=len(widths));t.autofit=False
 for col,w in zip(t.columns,widths):col.width=Inches(w)
 for i,line in enumerate(data):
  cells=t.add_row().cells
  for j,(c,v,w) in enumerate(zip(cells,line,widths)):
   c.width=Inches(w)
   p=c.paragraphs[0];p.alignment=0 if j==0 else 2
   p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(3)
   r=p.add_run(str(v).strip('*'));r.bold=i==0 or str(v).startswith('*');r.font.size=Pt(10.5)
   sh=E('w:shd');sh.set(qn('w:fill'),'D9DFE1' if not i else ('F0F2F2' if i%2 else 'FFFFFF'));c._tc.get_or_add_tcPr().append(sh)
def note(t):
 p=d.add_paragraph();p.paragraph_format.space_before=Pt(4);p.add_run(t).font.size=Pt(10.5)
a=pd.read_csv('comparison.csv')
names=['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9','Air plus class offset']
short=['XGBoost','Spatial Attention LSTM','ResNet–Transformer','Air + land-cover adjustment']
page(1,'How well does the model work in new areas?')
say('Across eight summers, *XGBoost had the highest mean R² in all three geographic tests.* Its score stayed near 0.80 when we doubled the block width. When we trained on a distant part of Fairfax County, its score fell to 0.7070.')
h('Overall performance across 36,213 site-year observations')
def show(k):
 t=[['Model','Original','Wider blocks','East–west']]
 for m,l in zip(names,short):
    line=[l]
    for v in ['base','wide','far']:
        z=a[a.design==v].set_index('model')[k]
        line.append(('*' if z[m]==(z.max() if k=='R2' else z.min()) else '')+format(z[m],'.4f' if k=='R2' else '.3f'))
    t.append(line)
 table(t,[2.91,1.05,1.42,1.32])
show('R2')
note('Mean annual R², 2018–2025. Higher is better. Each summer has equal weight. The baseline adds the historical mean surface–air difference for each land-cover class to local air temperature.')
h('Average error at the hottest 10% of sites')
show('hot_MAE')
note('Mean absolute error in °C. Lower is better. Sites were ranked by observed land surface temperature (LST) within each summer. Bold values mark the best observed score in each column.')
say('*The best choice depends on the question.* Spatial Attention LSTM had the lowest error at hot sites in the two block tests. ResNet–Transformer had the lowest error at hot sites when the model had to transfer between the east and west of the county.')
h('What the paper can claim')
say('The models estimate summer surface temperature from the same summer’s weather and satellite inputs. These tests measure how well the models work in places excluded from training. They do not establish five-year forecast skill or the cooling effect of planting trees.')
say('*Which XGBoost score should appear in the paper?* Report 0.8063 for the original five-seed mean. This table uses seed 590 throughout so the new comparisons use the same random seed as the original 0.8065 run. The wider and east–west tests each used one seed.')
page(2,'What changed when we separated the sites?')
say('All tests used the same 36,213 observations from 2018 through 2025. For each summer, we combined predictions from all held-out areas before scoring. Each site entered the test once per eligible summer.')
h('Three geographic tests')
say('*Original.* We divided 4 km squares into five groups. We held out one group at a time and excluded training observations within 450 m of its blocks.')
say('*Wider blocks.* We repeated the five-group test with 8 km squares and a 1.5 km buffer. The smallest measured gap between a test center and a refit center was 1.53 km. The median was 2.73 km.')
say('*East–west.* We divided the county at an easting of 1,600,000 m in EPSG:5070. To test the east, we trained only west of 1,586,000 m. To test the west, we trained only east of 1,614,000 m. The smallest measured gap was 14.04 km. Gaps use the larger of the east–west and north–south separations.')
h('XGBoost results by summer')
sco=pd.read_csv('annual.csv').query('model=="XGBoost-15"').pivot(index='year',columns='design',values='R2')
sco['far']=pd.read_csv('far/annual.csv').query('model=="XGBoost-15" and side=="all"').set_index('year').R2
k=pd.read_csv('coverage_annual.csv')
table([['Summer','Sites','Original R²','Wider R²','East–west R²']]+[[y,f'{n:,}']+[f'{x:.4f}' for x in sco.loc[y,['base','wide','far']]] for y,n in zip(k.year,k.n)],[1.18,1.02,1.52,1.31,1.67])
note('The wider test exceeded 0.80 in five summers. In 2025 it reached 0.7684. An eight-summer mean above 0.80 does not imply that every summer met that threshold.')
h('Why the distant test is harder')
say('For 2025, the wider refits used 28,406–36,471 earlier records. The distant refits used only 4,676–5,187. Geography, training volume and validation design changed together. We cannot attribute the full drop to distance alone.')
say('The direction mattered. XGBoost led when testing the east (R² 0.7325). Spatial Attention LSTM led when testing the west (0.7102). Both halves are within Fairfax County.')
page(3,'How reliable are the temperature estimates?')
say('*The hottest locations remain difficult.* In the wider test, XGBoost underestimated the hottest tenth by 2.21 °C on average. The corresponding shortfall was 1.83 °C for Spatial Attention LSTM and 1.95 °C for ResNet–Transformer.')
h('A separate check of prediction intervals')
say('The previous analysis used validation errors both to select training duration and to set the error margin. For this check we fixed XGBoost at 200 trees. We trained through two summers before the test, then used the previous summer’s reserved area only to set the margin. The model stayed fixed afterward.')
say('For each wider fold, we sorted absolute calibration errors and used rank ⌈0.95 × (n + 1)⌉. We added and subtracted this margin from the test estimates. Coverage is the share of Landsat observations inside those limits.')
table([['Summer','All sites','Hottest 10%','Mean margin']]+[[r.year,f'{r.coverage:.1%}',f'{r.hot_coverage:.1%}',f'±{r.halfwidth:.2f} °C'] for r in k.itertuples()]+[['*Mean','*93.3%','*77.4%','*±3.92 °C']],[1.36,1.5,1.78,2.06])
note('Target coverage was 95%. This separate fixed model scored R² 0.7915. These margins apply only to that model. Dependence between sites and changes between summers limit formal coverage claims.')
h('How much did the rankings depend on one summer?')
say('We removed each summer from the average in turn without retraining. XGBoost led on R² in seven of eight comparisons for each block design and five of eight for the east–west test. The distant advantage over ResNet–Transformer was small (0.0066 R²).')
say('For hot-site error, Spatial Attention LSTM led in all eight original comparisons and seven wider comparisons. ResNet–Transformer led in all eight distant comparisons. These are sensitivity checks on the same observations.')
h('Implication for heat planning')
say('Report the temperature error and direction of bias alongside R². In 2024 the intervals captured only 57.2% of the hottest sites. A countywide average can hide this weakness.')
page(4,'How the analysis connects to published work')
say('The studies below motivate the methods. We chose the exact distances, model sizes and thresholds for Fairfax. The underlined links open the sources.')
ref('Testing new summers and places',[('Meyer et al. (2018)','https://doi.org/10.1016/j.envsoft.2017.12.001'),('Roberts et al. (2017)','https://doi.org/10.1111/ecog.02881')],'For test year Y, the models trained on eligible observations from 2013 through Y−2. Validation in Y−1 selected 100, 200 or 300 trees or 4, 8 or 12 epochs. Each final fit used eligible data through Y−1. The two block designs reserved another group for validation. The east–west test validated within the training side. Test sites were excluded from every earlier training year.')
ref('Geographic separation',[('Valavi et al. (2019)','https://doi.org/10.1111/2041-210X.13107'),('Milà et al. (2022)','https://doi.org/10.1111/2041-210X.13851')],'We examined how prediction errors differed with distance. For each original model and summer, we averaged half the squared difference between pairs of errors in 500 m distance bands and divided by the annual error variance. We then averaged these ratios over summers.')
say('The first three consecutive bands reaching at least 95% of that variance began at 10.5 km for XGBoost and 14 km for both neural models. This descriptive rule motivated the distant test. It cannot prove spatial independence. We chose the split after inspecting errors, so it is exploratory.')
ref('Urban LST and spatial scale',[('Mitra & Zhang (2026)','https://doi.org/10.1016/j.uclim.2026.103058'),('Beijing multiscale study','https://www.mdpi.com/2072-4292/18/9/1287')],'The studies address urban surface temperature, geographic evaluation or scale. We checked 13 annual raster exports against sample values. XGBoost used individual pixels in 15 × 15 windows. The neural models used the center and nine tile summaries from 9 × 9 windows. The comparison therefore includes differences in inputs and architecture.')
ref('Uncertainty and selection',[('Oliveira et al. (2024)','https://jmlr.org/papers/v25/23-1553.html'),('Cawley & Talbot (2010)','https://jmlr.org/papers/v11/cawley10a.html')],'Separate calibration reduces reuse of validation data. The observed coverage still varies by season and heat level. Model development had already examined 2025, so these results describe retrospective performance. Independent confirmation would require a fresh summer or region.')
h('Recommended scope for the paper')
say('Lead with geographic transfer and errors at the hottest sites. Present the five-seed results in the main comparison and label the two new single-seed tests as sensitivity analyses. Keep any greening scenarios exploratory and the 2026–2030 outlook separate from the validation results.')
d.save('Fairfax_LST_Spatial_Validation.docx')
