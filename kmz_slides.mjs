// Render the data captured and verified by kmz_powerpoint.py.
import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
const [modulePath,stage,renderFlag,renderPath] = process.argv.slice(2);
const {Presentation,PresentationFile} = await import(pathToFileURL(modulePath));
const d = JSON.parse(await fs.readFile(path.join(stage,"data.json"),"utf8"));
const p = Presentation.create({slideSize:{width:1280,height:720}});
const c = {bg:"#F8F6F1",dark:"#112F32",ink:"#142E33",accent:"#10665F",muted:"#456365",
  pale:"#C2DFD4",gold:"#ECE098",white:"#FFFFFF",clay:"#8D4337",grid:"#D9E2DD"};
const tones = ["#482575","#3D5488","#28778D","#159284","#50A967","#AF8519","#9A6429"];
const windowColors = [c.accent,c.clay,"#625582"];
const paper = "Kelly, B., Malamud, S. and Zhou, K. (2024). The Virtue of Complexity in Return Prediction. The Journal of Finance 79, 459–503. https://doi.org/10.1111/jofi.13298";
const checkpoint = (d.preview?"Interim preview":"Final results")+" · "+d.draws.toLocaleString("en-US")+" matched draws";
const originalPlan = !d.preview && d.draws<d.plannedDraws ? "Originally planned "+d.plannedDraws.toLocaleString("en-US")+" draws" : "";
const provenance = "Source notebook: Kelly_Malamud_Zhou_WRDS.ipynb. Input and solver ID "+d.id+". Snapshot "+d.asof+". "+checkpoint+"."+(originalPlan?" "+originalPlan+".":"");
const manifest = {titles:[],tables:[],charts:{}};
const sampleLabel = {original:"Original WRDS sample through 2020",post:"January 2024 to December 2025"};
const num = (v,n=2)=>Number(v).toFixed(n).replace("-","−");
// Office workbooks retain 15 significant digits. Use a common precision for
// the editable chart cache and its workbook, well beyond any displayed value.
const chartData = values=>values.map(value=>Number(value.toPrecision(12)));
function txt(s,name,value,x,y,w,h,opts={}) {
  const sh=s.shapes.add({name,geometry:"textbox",position:{left:x,top:y,width:w,height:h},
    fill:"none",line:{fill:"none",width:0,style:"solid"}});
  sh.text=value;
  sh.text.style={typeface:opts.font||"Arial",fontSize:opts.size||26,color:opts.color||c.ink,
    bold:opts.bold||false,alignment:opts.align||"left",verticalAlignment:"top",insets:0,
    wrap:opts.wrap||"square",autoFit:"none"};
  return sh;
}
function slide(title,sub="",dark=false) {
  const s=p.slides.add();
  s.background.fill=dark?c.dark:c.bg;
  manifest.titles.push(title);
  if(dark){
    txt(s,"Title",title,66,174,1150,228,{font:"Georgia",size:80,color:c.white});
  } else {
    txt(s,"Title",title,64,42,1160,65,{font:"Georgia",size:46});
    if(sub) txt(s,"Subtitle",sub,67,121,1150,67,{size:23,color:c.muted});
  }
  return s;
}
function footer(s,detail) {
  txt(s,"Source",checkpoint+"   ·   "+detail,65,669,1152,30,{size:15,color:c.muted});
}
function notes(s,body) {s.speakerNotes.text=body+"\n\n"+paper+"\n\n"+provenance;}
function table(s,rows,widths,opts={}) {
  manifest.tables.push(p.slides.items.length);
  const y=opts.y??202, hh=opts.hh??48, rh=opts.rh??53;
  const t=s.tables.add({left:66,top:y,width:1148,height:hh+rh*(rows.length-1),
    rows:rows.length,columns:widths.length,columnWidths:widths,values:rows});
  t.styleOptions={headerRow:false,bandedRows:false,bandedColumns:false,firstColumn:false};
  t.borders.assign({style:"solid",fill:c.bg,width:2});
  for(let r=0;r<rows.length;r++){
    t.rows[r].height=r?rh:hh;
    for(let k=0;k<widths.length;k++){
      const ce=t.getCell(r,k);
      const emph=r>0 && (opts.highlight||[]).includes(k);
      ce.fill=r===0?c.dark:emph?"#E0EEE8":r%2?"#EEEFE9":"#F7F6F1";
      ce.text.style={typeface:"Arial",fontSize:r?(opts.body??26):(opts.head??21),
        color:r===0?c.white:emph?c.accent:c.ink,bold:!r||emph,alignment:k?"center":"left",
        verticalAlignment:"middle",insets:5,wrap:"none",autoFit:"none"};
    }
  }
}
function registerChart(){const i=p.slides.items.length;manifest.charts[i]=(manifest.charts[i]||0)+1;}
const axisText={typeface:"Arial",fontSize:15,fill:c.muted};
function scatter(s,pos,series,colors,xAxis,yAxis={}) {
  registerChart();
  s.charts.add("scatter",{position:pos,
    series:series.map((v,i)=>({name:v.name,xValues:chartData(v.x),values:chartData(v.y),
      line:{style:"solid",width:1.9,fill:colors[i]},marker:{symbol:"none"}})),
    scatterOptions:{style:"line"},hasLegend:false,
    xAxis:{textStyle:axisText,tickLabelPosition:"low",majorGridlines:null,...xAxis},
    yAxis:{textStyle:axisText,tickLabelPosition:"low",numberFormatCode:"General",
      majorGridlines:{style:"solid",fill:c.grid,width:.7},...yAxis},
    chartFill:c.bg,plotAreaFill:c.bg});
}
async function referenceImage(s,n,x,y,w,h) {
  const bytes=await fs.readFile(d.paper[n]);
  const scale=Math.min(w/bytes.readUInt32BE(16),h/bytes.readUInt32BE(20));
  const width=bytes.readUInt32BE(16)*scale,height=bytes.readUInt32BE(20)*scale;
  s.images.add({blob:bytes,contentType:"image/png",alt:"Published Figure "+n+" from Kelly, Malamud and Zhou",
    fit:"contain",position:{left:x+(w-width)/2,top:y+(h-height)/2,width,height}});
}

{
  const s=slide("The Virtue of Complexity\nin Return Prediction","",true);
  txt(s,"Journal","Kelly, Malamud & Zhou   ·   The Journal of Finance, 2024",70,72,1143,45,{size:24,color:c.pale});
  txt(s,"Subtitle","A WRDS replication and a two-year post-publication test",70,463,1132,79,{size:35,color:c.gold});
  txt(s,"Status",checkpoint+"   ·   Table I and Figures 7–11",70,originalPlan?594:634,1150,48,{size:21,color:c.pale});
  if(originalPlan) txt(s,"Original draw budget",originalPlan,70,640,1150,35,{size:19,color:c.pale});
  notes(s,"The paper studies when a highly parameterized model can recover signals in U.S. market returns. We compare the published diagnostics with the WRDS replication and evaluate the model on a later sample.");
}
{
  const s=slide("Forecasting the U.S. equity market","The paper asks whether a model with more features than observations can improve forecasts when ridge regression shrinks its fitted coefficients.");
  txt(s,"Signals","15 signals → 12,000 features",65,222,1149,100,{font:"Georgia",size:54,color:c.accent});
  txt(s,"Model description","The nonlinear model combines the same monthly predictors used by linear ridge. Table I fixes the penalty at 1,000 and trains on rolling windows of 12, 60 or 120 months.",68,325,1140,112,{size:30});
  txt(s,"Dates","The original tests end in December 2020. The models continue training through 2021–2023. We then score the same 24 return months from January 2024 through December 2025.",68,468,1140,132,{size:27,color:c.muted});
  footer(s,"Monthly CRSP value-weighted S&P constituent returns from WRDS, including dividends");
  notes(s,"The target is monthly excess equity return divided by lagged volatility. The 15 signals follow the archive’s lag and dating conventions. Paired sine and cosine transformations use Gaussian weights and bandwidth 2. The first historical return times are January 1931, 1935 or 1940. Updated macro observations follow the paper’s dating convention and may be revised. The newer test therefore evaluates subsequent return dates using the available macro vintage. Source series: WRDS CRSP msp500 and msp500_v2 and the updated Goyal–Welch workbook (https://sites.google.com/view/agoyal145).");
}
{
  const s=slide("The historical comparison with Table I","The nonlinear model uses 12,000 features. Predictive R² measures forecast accuracy. The annualized Sharpe ratio measures the performance of its market-timing strategy.");
  table(s,[["Training window","Paper R² (%)","WRDS R² (%)","Paper Sharpe","WRDS Sharpe"],...d.headline],[260,218,218,226,226],{y:238,rh:62,hh:60,highlight:[2,4]});
  txt(s,"Largest gaps","Across the three windows, the largest absolute gaps from the published figures were "+d.r2gap+" percentage points of R² and "+d.srgap+" in Sharpe.",68,524,1142,91,{size:28,bold:true,color:c.accent});
  footer(s,"Original sample through December 2020");
  notes(s,"Published values are compared at their printed precision. Extra trailing zeros are shown for alignment. Table I averages model forecasts before evaluating the ensemble. Figures 7–9 average each fitted model’s performance statistics over random-feature draws. These two aggregation methods can yield different numerical results. Full Table I metrics for all models appear later in this presentation.");
}

const figureTitle={7:"Complexity and forecast accuracy",8:"Complexity and market timing",9:"Longer training windows"};
const curveNotes={
  7:"The upper panels measure predictive R² and the squared norm of the coefficient vector. The lower panels measure the mean and volatility of monthly timing returns in volatility-standardized units. For each draw, features are nested as P increases.",
  8:"The first panel reports the annualized timing Sharpe ratio. The remaining panels compare the timing strategy with the market through its monthly regression intercept, annualized information ratio and conventional alpha t-statistic.",
  9:"Each panel reports either the annualized information ratio against the market or the t-statistic of market alpha. The first row uses 60 training months and the second row uses 120. This setup allows the reader to compare both window lengths at a given feature-to-month ratio."};
const zLabels=["0.001","0.01","0.1","1","10","100","1,000"];
for(const n of [7,8,9]){
  for(const sample of ["original","post"]){
    const panel=d.panels[n][sample];
    const low=panel[0].series[0];
    const atInterpolation=low.x.findIndex(v=>Math.abs(v)<1e-10);
    const last=a=>a.series.at(-1).y.at(-1);
    const resultText={
      7:"With 12 features and 12 training months, R² was "+num(low.y[atInterpolation],1)+"% at z = 0.001.",
      8:"With 12,000 features and z = 1,000, the 12-month model’s Sharpe was "+num(last(panel[0]))+".",
      9:"At 12,000 features and z = 1,000, IR was "+num(last(panel[0]))+" (60 months) and "+num(last(panel[2]))+" (120 months)."
    };
    const period=sample==="original"?"Through 2020":"2024–2025";
    const s=slide("Figure "+n+" · "+figureTitle[n],period+"   ·   "+resultText[n]);
    for(let i=0;i<4;i++){
      const x=67+(i%2)*579,y=171+Math.floor(i/2)*205;
      txt(s,"Panel "+(i+1),panel[i].title,x,y,550,32,{size:21,bold:true});
      const lines=panel[i].series.map((v,j)=>({name:"z = "+zLabels[j],...v}));
      scatter(s,{left:x+2,top:y+30,width:553,height:168},lines,tones,
        {min:n===9?-2:-1,max:3,majorUnit:1,numberFormatCode:"0"});
    }
    txt(s,"X axis","Horizontal scale · log₁₀(features / training months). Zero marks one feature per observation.",66,586,1164,30,{size:18,color:c.muted});
    txt(s,"Ridge penalties","Ridge penalty",67,625,150,29,{size:18,bold:true});
    zLabels.forEach((word,i)=>txt(s,"Legend "+i,word,235+i*132,624,112,27,{color:tones[i],bold:true,size:19,align:"center"}));
    const first=panel[0].series.at(-1).y.at(-1);
    footer(s,"Figure "+n+"   ·   "+sampleLabel[sample]);
    notes(s,curveNotes[n]+" The journal uses a broken horizontal axis. The notebook and these charts cover the full feature grid on a continuous base-10 log scale. A value of 2 means 100 features per training month. Compare the figures at the same P/T values. Each series uses every feature count and one of the seven ridge penalties from 0.001 to 1,000. Individual axes scale to their own units. For 12,000 features and z=1,000, the upper-left panel ends at "+num(first,4)+" in this sample. The original journal artwork appears in the source comparison slides.");
  }
}
{
  const s=slide("Figure 10 · Monthly market positions","Each curve shows the trailing six-month average of the ensemble position. The original and post-publication samples use the same forecasting rule.");
  for(const [i,sample] of ["original","post"].entries()){
    const x=67+i*583;
    txt(s,"Sample "+i,sampleLabel[sample],x,202,555,38,{size:22,bold:true});
    const axis= i ? {min:2024,max:2026,majorUnit:1,numberFormatCode:"0"}:{min:1930,max:2021,majorUnit:15,numberFormatCode:"0"};
    scatter(s,{left:x,top:245,width:555,height:276},d.positions[sample],windowColors,axis);
  }
  txt(s,"Training windows","Training window",68,527,178,32,{size:19,bold:true});
  ["12 months","60 months","120 months"].forEach((v,i)=>txt(s,"Window "+i,v,260+i*200,527,176,32,{size:20,bold:true,color:windowColors[i]}));
  const old=d.long_positions.original,post=d.long_positions.post;
  txt(s,"Position detail","At the 12-month window, the smoothed position was positive in "+num(100*old[0]/old[1],1)+"% of historical months and "+post[0]+" of "+post[1]+" months in 2024–2025.",68,586,1138,60,{size:23,color:c.muted});
  footer(s,"Ensemble forecasts from the nonlinear ridge model");
  notes(s,"These are volatility-standardized forecast positions. Moving averages are calculated before slicing the post-publication period. Positive values are long positions. All months are included at their actual dates. Recession shading for the original sample is shown in the notebook and published exhibit. Shading follows NBER business cycle dates, https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions.");
}
for(const sample of ["original","post"]){
  const s=slide("Figure 11 · Which signals affect forecasts?",sampleLabel[sample]+"   ·   Full 12-month model minus the same model refit after dropping one input");
  const v=d.omissions[sample];
  for(const [i,[key,title,fill]] of [["r2","Drop in R² (percentage points)",c.accent],["sr","Drop in annualized Sharpe",c.clay]].entries()){
    const x=65+i*582;
    txt(s,"Omission heading "+i,title,x,180,552,38,{size:23,bold:true});
    registerChart();
    s.charts.add("bar",{position:{left:x,top:224,width:565,height:369},categories:[...v.names].reverse(),
      series:[{name:title,values:chartData([...v[key]].reverse()),fill}],barOptions:{direction:"bar",grouping:"clustered",gapWidth:55},hasLegend:false,
      xAxis:{textStyle:axisText,majorGridlines:null,tickLabelPosition:"low"},
      yAxis:{textStyle:axisText,numberFormatCode:"General",majorGridlines:{style:"solid",fill:c.grid,width:.7}},
      chartFill:c.bg,plotAreaFill:c.bg});
  }
  const k=v.r2.indexOf(Math.max(...v.r2));
  txt(s,"Omission result","The largest R² drop was "+num(v.r2[k])+" percentage points when the model omitted "+v.names[k]+".",67,599,1133,55,{size:23,color:c.muted});
  footer(s,"15 predictor omissions estimated with paired random features");
  notes(s,"Positive differences indicate that omitting the variable reduced performance. The paired random weights are identical between the full and omission fits for the included variables. Variables are ordered by original-sample R² importance on both slides. Predictor codes follow Goyal–Welch. Lag_excess is the prior market excess return, ltr the long-term government bond return, and dfr the default return spread. Coefficients from models without the predictor are refit.");
}
{
  const s=slide("Market forecasts in 2024–2025","Both strategies make one forecast each month. Predictive R² uses the variance of forecast errors relative to the variance of realized, volatility-standardized market returns.");
  table(s,[["Training window","Nonlinear R² (%)","Linear R² (%)","Nonlinear Sharpe","Linear Sharpe"],...d.forward],[225,236,211,253,223],{y:225,hh:63,rh:64,body:30,highlight:[1,3]});
  txt(s,"Post conclusion","Nonlinear ridge beat linear ridge in "+d.wins["R² (%)"]+" of 3 windows on R² and "+d.wins.Sharpe+" of 3 on timing Sharpe. Nonlinear R² was positive in "+d.positive+" of 3 windows.",66,515,1149,100,{size:28,bold:true,color:c.accent});
  footer(s,"24 monthly returns from January 2024 through December 2025");
  notes(s,"A negative predictive R² means the variance of forecast errors exceeds that of the realized standardized target. A negative R² can coexist with a positive timing Sharpe ratio. The historical and forward rows use identical settings. Both models update throughout the holdout with data available under the paper’s dating convention.");
}
{
  const s=slide("How much can 24 months tell us?","Paired 95% intervals for nonlinear ridge minus linear ridge. R² differences are in percentage points.");
  table(s,[["Training window","Measure","Difference","95% low","95% high"],...d.intervals],[251,237,222,219,219],{y:182,hh:43,rh:46,body:22,highlight:[2]});
  txt(s,"Inference",d.covered+" of the 6 intervals include zero. Additional random-feature draws reduce simulation noise. The newer test still contains 24 realized monthly returns.",68,528,1138,92,{size:26,bold:true,color:c.accent});
  footer(s,"4,999 paired circular block-bootstrap samples, using three-month blocks");
  notes(s,"The exploratory percentile intervals condition on the fitted forecasts. The same 24 realized months are reused across the three training windows. The intervals are marginal and do not adjust for multiple comparisons.");
}
const tableKeys=["Table I, published","Original WRDS","Post-publication WRDS"];
const tableTitles=["Table I · Published estimates","Table I · Original WRDS sample","Table I · 2024–2025 extension"];
for(const [i,key] of tableKeys.entries()){
  const s=slide(tableTitles[i],"Rolling windows of 12, 60 and 120 months. Ridgeless and linear denote the two linear models. Nonlinear denotes the random-feature ridge model.");
  const labels=["Window · model","R²\n(%)","Sharpe","t(mean)","IR vs\nmarket","t(α) vs\nmarket","IR vs\nlinear","t(α) vs\nlinear","Max\nloss","Skew"];
  table(s,[labels,...d.full[key]],[188,116,102,102,112,112,111,111,100,94],{y:189,hh:57,rh:40,body:20,head:17,highlight:[1,2]});
  txt(s,"Interpretation","IR is the annualized information ratio. Max loss is measured in the paper’s volatility-standardized strategy units. A dash marks an inapplicable benchmark comparison.",66,620,1157,45,{size:17,color:c.muted});
  footer(s,i===0?"Published Table I, page 495. The 12-month ridgeless R² uses the text’s uncensored estimate.":key);
  notes(s,"IR and the alpha t-statistic are shown relative to the market and relative to the linear ridge timing strategy. The latter comparison applies only to nonlinear ridge. The maximum loss is minus the minimum monthly strategy return after applying the paper's volatility standardization. Values retain their original units; published values are rounded in the source. Table I in the paper averages 1,000 feature draws for the nonlinear ensemble.");
}
for(const group of [[7,8],[9,10],[11]]){
  const both=group.length==2;
  const s=slide(both?"Published Figures "+group[0]+" and "+group[1]:"Published Figure 11","Original exhibits from Kelly, Malamud and Zhou. The corresponding WRDS figures earlier in the presentation use the same model settings.");
  for(const [i,n] of group.entries()){
    const x=both?64+i*582:207;
    txt(s,"Original source label "+n,"Figure "+n+"   ·   Journal page "+({7:490,8:491,9:492,10:493,11:496}[n]),x,177,both?550:865,27,{size:19,color:c.muted,align:"center"});
    await referenceImage(s,n,x,211,both?555:865,424);
  }
  footer(s,"Kelly, Malamud & Zhou (2024), The Journal of Finance, 79, 459–503");
  notes(s,"Reproduced unaltered from the paper supplied with this study. The original journal artwork provides a visual reference for the replication. The newer return sample is an extension and has no published counterpart.");
}
await (await PresentationFile.exportPptx(p)).save(path.join(stage,"candidate.pptx"));
await fs.writeFile(path.join(stage,"manifest.json"),JSON.stringify(manifest));
if(renderFlag==="--render"){
  await fs.mkdir(renderPath,{recursive:true});
  for(const [i,s] of p.slides.items.entries()){
    const b=await p.export({slide:s,format:"png",scale:1});
    await fs.writeFile(path.join(renderPath,"slide-"+String(i+1).padStart(2,"0")+".png"),new Uint8Array(await b.arrayBuffer()));
  }
}
