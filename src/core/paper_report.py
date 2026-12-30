from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
from pathlib import Path
import numpy as np
import pandas as pd
d=Document()
s=d.sections[0]
s.page_width=Inches(8.5);s.page_height=Inches(11)
s.left_margin=s.right_margin=Inches(.87)
s.top_margin=Inches(.82);s.bottom_margin=Inches(.8)
s.header_distance=s.footer_distance=Inches(.42)
for key,size in [('Normal',12),('Title',19),('Heading 1',18),('Heading 2',14),('Header',9),('Footer',9)]:
 st=d.styles[key];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string('000000')
 st.font.bold=key.startswith('Heading') or key in ('Title','Header')
 for k in list(st.element.rPr.rFonts.attrib):
    if 'theme' in k.lower():del st.element.rPr.rFonts.attrib[k]
 pf=st.paragraph_format;pf.space_after=Pt(6);pf.space_before=Pt(6 if key=='Heading 2' else 0);pf.line_spacing=1.07
 for b in st.element.xpath('./w:pPr/w:pBdr'):b.getparent().remove(b)
s.header.paragraphs[0].text='FAIRFAX COUNTY     /     URBAN HEAT RESEARCH                                      14 DECEMBER 2026'
ft=s.footer.paragraphs[0];ft.text='Md Zidanur Rahman Zidan     /     George Mason University                                                   '
field=E('w:fldSimple');field.set(qn('w:instr'),'PAGE');ft._p.append(field)
def page(name):
 p=d.add_paragraph(name,style='Heading 1');p.paragraph_format.page_break_before=True
def head(name):d.add_paragraph(name,style='Heading 2')
def say(st,small=False):
 p=d.add_paragraph()
 for i,w in enumerate(st.split('*')):
    r=p.add_run(w);r.bold=i%2==1
    if small:r.font.size=Pt(10.5);r.italic=True
 if small:p.paragraph_format.space_before=Pt(4)
def chart(n,caption):
 p=d.add_paragraph();p.alignment=1;p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1
 p.add_run().add_picture('plots/'+n+'.png',width=Inches(6.45))
 say(caption,True)
def table(headers,body,widths,sz=11):
 t=d.add_table(rows=len(body)+1,cols=len(headers));t.autofit=False
 for c,w in zip(t.columns,widths):c.width=Inches(6.74*w/sum(widths))
 for j,(row,vals) in enumerate(zip(t.rows,[headers]+body)):
    if not j:row._tr.get_or_add_trPr().append(E('w:tblHeader'))
    for k,(c,w,v) in enumerate(zip(row.cells,widths,vals)):
        c.width=Inches(6.74*w/sum(widths))
        fill=E('w:shd');fill.set(qn('w:fill'),'DBDFE2' if not j else 'F1F3F4' if j%2 else 'FFFFFF');c._tc.get_or_add_tcPr().append(fill)
        p=c.paragraphs[0];p.alignment=0 if not k else 2
        pf=p.paragraph_format;pf.space_before=Pt(2.6);pf.space_after=Pt(2.6);pf.line_spacing=1
        r=p.add_run(str(v));r.bold=not j;r.font.size=Pt(sz)
def read(n):return pd.read_csv('paper/'+n+'.csv')
M=['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']
names=['XGBoost 15×15','Spatial Attention LSTM 9×9','ResNet–Transformer 9×9']
v=read('seed_stability')
geo=v.query("test=='spatiotemporal'").set_index('model').loc[M]
temp=v.query("test=='temporal'").set_index('model').loc[M]
d.add_paragraph('Summer land surface temperature in Fairfax County',style='Title')
say('How well do the models estimate land surface temperature (LST) in a new summer and in areas omitted from training? The comparison covers 36,213 observations at 6,056 sites over eight summers, 2018–2025.')
head('Three models after five training runs each')
b=[]
for name,m in zip(names,M):
 r=geo.loc[m];b.append([name,f'{temp.loc[m].r2_mean:.4f}',f'{r.r2_mean:.4f}',f'{r.mae_c_mean:.3f}',f'{r.hot_mae_c_mean:.3f}'])
table(['Model and patch','Time R²','Area R²','MAE °C','Hot MAE °C'],b,[2.55,.88,.88,.85,1.16])
say('Time R² allows previous data from the same areas. Area R² also withholds whole areas. Both mean absolute errors (MAE) use the area test. Hot MAE covers the hottest 10% by observed LST each year. Each summer and each random seed has equal weight.',True)
say('Use *'+names[M.index(geo.r2_mean.idxmax())]+'* for overall geographic performance and *'+names[M.index(geo.hot_mae_c_mean.idxmin())]+'* for the hottest sites. Keep the other model as a comparison. The ranking depends on the question.')
say('*Averaging predictions first* gave geographic R² of 0.8093 for XGBoost, 0.8028 for ResNet–Transformer and 0.8015 for Spatial Attention LSTM. This exploratory ensemble combines five estimates at each site before scoring. The main table averages scores after evaluating each run separately.')
head('Performance varied across summers')
chart('annual','Geographic R² by test summer for the original run (seed 590). Later diagnostics use this run unless otherwise stated.')
say('In the original run, XGBoost averaged 0.8065 in the area test. Its 2025 score was 0.7693. ResNet–Transformer led that year at 0.7856. An eight-year average above 0.80 does not imply that every summer reached 0.80.')
head('What the paper can claim')
say('The models estimate Landsat summer surface temperatures using conditions observed during the same summer. The strongest paper would focus on how much neighborhood information helps, where errors remain and how estimates change under alternative land-cover assumptions.')
page('How reliable are the results?')
head('Training, validation and testing')
say('For each test summer, training began in 2013. For the 2025 test, the models learned from 2013–2023. The 2024 validation errors determined how many trees or training epochs to use. Each model was then fitted again on 2013–2024 before estimating 2025.')
say('The area test rotated five groups of 4 km blocks. A separate group supplied validation sites. Training excluded both groups and a 450 m buffer. The final fit restored the validation areas and kept the test areas and their buffer out.')
say('*Checks passed.* In the time test, 35,750 of 36,213 records came from sites seen in earlier training years. In the area test, none did. The closest training and test centers were at least 480 m apart. Previous analyses examined 2025, so it is a repeat benchmark.')
head('How much did training randomness matter?')
table(['Area test','Mean R²','SD','Lowest','Highest'],[[nm,*[f'{geo.loc[m,k]:.4f}' for k in ['r2_mean','r2_std','r2_min','r2_max']]] for nm,m in zip(names,M)],[2.7,1,.8,.95,.95])
say('Each value summarizes eight annual scores per seed. SD measures variation across five seeds, with the same sites and training duration. This range excludes variation from new summers.',True)
head('What did neighboring pixels add?')
ab=read('experiments_summary').query("test=='spatiotemporal'").pivot(index='model',columns='variant',values='r2')
table(['Inputs at each site','XGBoost','Attention LSTM','ResNet–Trans.'],[[label,*[f'{ab.loc[m,k]:.4f}' for m in M]] for k,label in [('point','Center only'),('coords','Center + coordinates'),('neighbors','Center + neighborhood'),('590','All inputs')]],[2.05,1.1,1.45,1.4])
r=ab.loc[M[0]]
say(f'XGBoost gained {r["590"]-r.coords:.4f} R² when surrounding pixels were added to the center and coordinates. Adding coordinates to the neighborhood model changed R² by {r["590"]-r.neighbors:+.4f}. A simple baseline using air temperature and the typical surface–air difference for each land-cover class scored 0.6131.')
say('These comparisons use seed 590 and fixed training durations. XGBoost used all pixels in a 450 m square. Neural networks used nine summaries and the center of a 270 m square. In the center-only neural tests, the center replaced each surrounding tile. The architectures and input representations differ.',True)
say('Two of the 57,085 matched records had a center vegetation or built-up index outside the usual −1 to 1 range. Both were retained to preserve comparability. The study covers locations with usable thermal observations and complete 15×15 patches.',True)
page('Where did the models make mistakes?')
chart('temperature','2025 geographic test, 4,288 sampled sites. All panels show °C. Blue means the model estimated a cooler surface than Landsat recorded. Red means it estimated a warmer one. White gaps have no plotted samples. Scale bar in projected grid coordinates.')
head('Errors by land cover')
c=read('cover_errors').query("test=='spatiotemporal' and year=='Pooled'")
q=c.pivot(index='cover',columns='model',values='MAE')
groups=['High intensity','Medium intensity','Low intensity','Developed open space','Deciduous forest','Mixed forest','Woody wetlands','Open water']
table(['Land cover','Records','XGBoost','Attention LSTM','ResNet–Trans.'],[[k,f'{c[c.cover==k].n.iloc[0]:,}',*[f'{q.loc[k,m]:.2f}' for m in M]] for k in groups],[1.94,.84,1,1.48,1.35],10.5)
say('Pooled geographic MAE in °C across 2018–2025. Each observation has equal weight here. The supplementary tables include all 15 classes. Some classes have very few records.',True)
say('*High-intensity development was harder to estimate.* XGBoost missed by 2.28°C on average, compared with 1.28°C in deciduous forest. Its MAE was 2.24°C for pixels with one valid observation and 1.50°C for those with six or more. These groups also differ in year and location.')
say('*Errors clustered geographically.* XGBoost’s annual Moran’s I ranged from 0.276 to 0.525. All 24 model-year tests showed positive clustering (999 permutations, adjusted p = 0.001). Nearby errors can move together, so the uncertainty checks resampled whole blocks.')
page('Uncertainty and the hottest locations')
head('How often did the error bands contain the observation?')
a=read('interval_year').query("test=='spatiotemporal'")
table(['Test year','Observations','± margin °C','All sites','Hottest 10%'],[[str(int(r.year)),f'{int(r.n):,}',f'{r.mean_halfwidth:.2f}',f'{100*r.coverage:.1f}%',f'{100*r.hot_coverage:.1f}%'] for r in a.itertuples()],[1,1.38,1.3,1,1.25])
say(f'The target was 95% coverage. XGBoost covered {a.coverage.mean():.1%} of sites and {a.hot_coverage.mean():.1%} of the hottest sites on average. The mean margin was ±{a.mean_halfwidth.mean():.2f}°C. The year-by-year results show how reliably earlier errors transferred to a new summer.')
say('Each fold used the previous validation summer’s absolute errors to set a symmetric margin. Validation also selected training duration, and the model was refitted. These are empirical checks with no guaranteed coverage.',True)
chart('uncertainty','2025 XGBoost sample locations in °C. Left shows the standard deviation across five runs. Middle shows the validation-based margin shared by each fold. Right shows the change under the greener profile at developed sites only. The first two panels measure different sources of uncertainty.')
head('How certain is the difference between models?')
say('In the original run, Spatial Attention LSTM lowered hot-site MAE by 0.235°C versus XGBoost. The middle 95% of differences ranged from 0.144 to 0.340°C across 2,000 paired resamples of 4 km blocks. For all sites, the corresponding range was −0.039 to +0.027°C. These ranges hold models, years and hot-site membership fixed.')
page('How did vegetation and pavement scenarios compare?')
say('I changed the inputs around 2,907 developed sites from the 2025 geographic test. I kept weather, terrain, location and land-cover class fixed. Negative values below indicate cooler estimates. These are sensitivity tests, and they do not establish the effect of an intervention.')
q=read('scenario_comparison').pivot(index='scenario',columns='model',values='mean')
table(['Mean change in LST (°C)','XGBoost','Attention LSTM','ResNet–Trans.'],[[label,*[f'{q.loc[k,m]:+.2f}' for m in ['XGBoost','SpatialAttention-LSTM','ResNet-Transformer']]] for k,label in [('green05','NDVI +0.05'),('green10','NDVI +0.10'),('pave05','Impervious +5 points'),('pave10','Impervious +10 points'),('combined','NDVI +0.10, impervious −10'),('analog','Matched greener profile')]],[2.55,1,1.5,1.35],10.5)
say('Each target applies to developed pixels within the model’s patch. Changes taper near the class-specific 1st and 99th percentiles in training data. Points refer to percentage points of impervious cover. NDVI is a vegetation index.',True)
head('Why does changing NDVI alone suggest warming?')
say('Greener sites in the observed 2025 developed sample were generally cooler. NDVI was also strongly related to EVI, another vegetation index, and NDBI, a built-up index. Changing only NDVI breaks those relationships. The apparent warming is a warning about this experiment. It is not evidence that trees cause warming.')
head('A comparison using combinations observed in training')
say('For each eligible pixel, I looked for a greener, less paved example in the same land-cover class. I transferred its NDVI, EVI, NDBI and imperviousness together. Across the XGBoost patches, average NDVI rose by 0.075 and imperviousness fell by 6.18 points. All three models estimated lower temperatures on average.')
say('As a control, XGBoost also received profiles with nearly unchanged NDVI and imperviousness. On cells eligible for both substitutions, the control changed estimated LST by −0.06°C and the greener profile by −1.14°C. The difference was −1.08°C. The matched examples can still differ in other ways.')
head('Which inputs mattered to XGBoost?')
say('The largest mean absolute contributions to the estimated surface–air difference came from land cover (1.41°C), imperviousness (1.38°C) and NDBI (0.94°C). NDVI contributed 0.22°C. TreeSHAP contributions were summed across each variable’s pixels before taking absolute values at all 4,288 sites. Air temperature entered separately when converting the result to LST.')
page('A separate check of the 2026–2030 outlook')
say('The projection target is the average of sampled summer surface temperatures across Fairfax County. The forecast models used only earlier annual values. For each of ten starting dates from 2011 to 2020, I forecast the next five summers and compared them with observations. The 50 errors overlap in time.')
a=read('forecast_model').query("series=='all'").sort_values('mae')
u=read('outlook').query("series=='all'").pivot(index='model',columns='year',values='mean_c')
table(['Method','MAE','2026','2027','2028','2029','2030'],[[r.model,f'{r.mae:.2f}',*[f'{n:.2f}' for n in u.loc[r.model]]] for r in a.itertuples()],[1.7,.71,.73,.73,.73,.73,.73],10.5)
say('All values are °C. MAE summarizes the historical tests. The five annual estimates use the series through 2025. The 2026 value is an estimate from that cutoff, not an observed 2026 measurement.',True)
chart('outlook','The historical series averages available sample sites each year. The shaded period shows four projections. Site availability varies. Landsat 5/7 supplied 2000–2012 data and Landsat 8/9 supplied 2013–2025 data.')
say('*Keep this outlook exploratory.* Linear trend had the lowest historical MAE (1.87°C), but its estimated rise from 2026 to 2030 was only 0.56°C. When restricted to the newer satellite era, just one complete five-year backtest remained and the five-year mean ranked first by MAE. Neither approach resolves year-to-year weather.')
head('What to settle before submission')
say('Describe the target as the median of valid summer Landsat observations at each site. Use the difference between the summer LST and air-temperature medians. The export also contains the median of scene-level differences, which gives a different value. Preserve the year and area splits, report variability across seeds, and label 2025 as a previously examined benchmark.')
d.core_properties.author='Md Zidanur Rahman Zidan'
d.core_properties.title='Fairfax summer LST | Model verification and scenario analysis'
d.save('Fairfax_LST_Analysis.docx')
