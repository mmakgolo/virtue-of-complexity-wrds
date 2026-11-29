// Build the seminar slides from the checkpoint verified by kmz_powerpoint.py.
import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
const [modulePath,stage,renderFlag,renderPath] = process.argv.slice(2);
const {Presentation,PresentationFile} = await import(pathToFileURL(modulePath));
const d = JSON.parse(await fs.readFile(path.join(stage,"data.json"),"utf8"));
const p = Presentation.create({slideSize:{width:1280,height:720}});
const manifest = {titles:[],tables:[],charts:{},comparisons:{}};
const ink="#20272C",soft="#525F64",accent="#205F77",grid="#D9DFE1",white="#FFFFFF";
const wash="#EAF2F4",light="#F3F4F2",rule="#A0ADB0";
const sans="Arial",serif="Georgia";
// Use the paper's legend order and recognizable line colors on the matched panels.
const penalties=["0.001","0.01","0.1","1","10","100","1,000"];
const curveColors=["#2564B3","#D94B22","#DA8C00","#702699","#438516","#3CA5D3","#BC1435"];
const positionColors=["#276799","#D77A3E","#9B882C"];
const cite="Kelly, B., Malamud, S. and Zhou, K. (2024). The Virtue of Complexity in Return Prediction. The Journal of Finance, 79, 459–503. https://doi.org/10.1111/jofi.13298";
const pages={7:490,8:491,9:492,10:493,11:496};
const windows=[12,60,120];
const num=(v,n=2)=>Number(v).toFixed(n).replace("-","−");
const chartData=values=>values.map(v=>Number(v.toPrecision(12)));
function txt(s,name,value,x,y,w,h,o={}){
  const sh=s.shapes.add({name,geometry:"textbox",position:{left:x,top:y,width:w,height:h},
    fill:"none",line:{style:"solid",width:0,fill:"none"}});
  sh.text=value;
  sh.text.style={typeface:o.font||sans,fontSize:o.size||24,color:o.color||ink,bold:o.bold||false,
    alignment:o.align||"left",verticalAlignment:"top",insets:0,autoFit:"none",wrap:o.wrap||"square"};
  return sh;
}
function line(s,name,x,y,w,color=rule){
  s.shapes.add({name,geometry:"rect",position:{left:x,top:y,width:w,height:1},
    fill:color,line:{fill:"none",width:0,style:"solid"}});
}
function blank(title){
  const s=p.slides.add(); s.background.fill=white; manifest.titles.push(title); return s;
}
function page(title,context){
  const s=blank(title);
  txt(s,"Title",title,53,36,1174,63,{font:serif,size:43});
  if(context) txt(s,"Context",context,55,106,1170,53,{size:23,color:soft});
  return s;
}
function notes(s,body,source=""){s.speakerNotes.text=body+(source?"\n\n"+source:"");}
function finding(s,copy,y=612){
  line(s,"Reading rule",56,y,1167);
  txt(s,"Interpretation",copy,56,y+13,1166,62,{size:24,font:serif});
}
function table(s,rows,widths,o={}){
  manifest.tables.push(p.slides.items.length);
  const top=o.top??228,hh=o.hh??48,rh=o.rh??58,left=o.left??56;
  const t=s.tables.add({left,top,width:widths.reduce((a,b)=>a+b,0),height:hh+rh*(rows.length-1),
    rows:rows.length,columns:widths.length,columnWidths:widths,values:rows});
  t.styleOptions={headerRow:false,bandedRows:false,bandedColumns:false,firstColumn:false};
  t.borders.assign({style:"solid",fill:white,width:1});
  for(let r=0;r<rows.length;r++){
    t.rows[r].height=r?rh:hh;
    for(let k=0;k<widths.length;k++){
      const cell=t.getCell(r,k),em=(o.our||[]).includes(k);
      cell.fill=!r?(em?"#D8E7EC":light):(em?"#F0F5F6":white);
      cell.text.style={typeface:sans,fontSize:r?(o.body??24):(o.head??19),
        color:em?accent:ink,bold:!r||(r>0&&o.boldOur&&em),alignment:k?"center":"left",
        verticalAlignment:"middle",insets:4,wrap:"none",autoFit:"none"};
    }
  }
  return t;
}
function registerChart(){
  const i=p.slides.items.length;manifest.charts[i]=(manifest.charts[i]||0)+1;
}
function scatter(s,pos,series,colors,xAxis,compact=false,yScale={}){
  registerChart();
  const labels={typeface:sans,fontSize:compact?12:15,fill:soft};
  s.charts.add("scatter",{position:pos,hasLegend:false,
    series:series.map((v,i)=>({name:v.name,xValues:chartData(v.x),values:chartData(v.y),
      line:{style:"solid",width:compact?1.6:2,fill:colors[i]},marker:{symbol:"none"}})),
    scatterOptions:{style:"line"},
    xAxis:{textStyle:labels,tickLabelPosition:"low",majorGridlines:null,...xAxis},
    yAxis:{textStyle:labels,tickLabelPosition:"low",numberFormatCode:"General",
      majorGridlines:{style:"solid",fill:grid,width:.65},...yScale},chartFill:white,plotAreaFill:white});
}
function sourceLabels(s,n){
  txt(s,"Published source","Published Figure "+n,56,160,550,35,{size:22,bold:true});
  txt(s,"Replication source","Our WRDS replication",650,160,574,35,{size:22,bold:true,color:accent});
  line(s,"Left source rule",56,197,555);
  line(s,"Right source rule",650,197,574,accent);
}
async function originalImage(s,n,x,y,w,h){
  const bytes=await fs.readFile(d.paper[n]);
  const scale=Math.min(w/bytes.readUInt32BE(16),h/bytes.readUInt32BE(20));
  const width=bytes.readUInt32BE(16)*scale,height=bytes.readUInt32BE(20)*scale;
  s.images.add({blob:bytes,contentType:"image/png",alt:"Original Figure "+n+" from Kelly, Malamud and Zhou, journal page "+pages[n],
    fit:"contain",position:{left:x+(w-width)/2,top:y+(h-height)/2,width,height}});
  manifest.comparisons[p.slides.items.length]=n;
}
function penaltyKey(s,x,y,compact=false){
  const w=compact?565:1130;
  const left=x+(compact?70:126), item=(w-(left-x))/7;
  txt(s,"Penalty label","Penalty z",x,y,compact?70:115,25,{size:compact?14:18,bold:true});
  penalties.forEach((v,i)=>txt(s,"Penalty "+v,v,left+i*item,y,item,25,
    {color:curveColors[i],bold:true,size:compact?14:18,align:"center"}));
}
function windowKey(s,x,y,compact=false){
  const ww=compact?135:222;
  windows.forEach((w,i)=>txt(s,"Window "+w,w+" months",x+i*ww,y,ww,28,
    {size:compact?16:20,bold:true,color:positionColors[i],align:"center"}));
}
const curveTitles={
  7:["A   Forecast R² (%)","B   Squared coefficient norm","C   Mean monthly timing return","D   Monthly timing volatility"],
  8:["A   Annualized Sharpe","B   Monthly market alpha","C   Annualized information ratio","D   Alpha t-statistic"],
  9:["A   Information ratio, 60 months","B   Alpha t-statistic, 60 months","C   Information ratio, 120 months","D   Alpha t-statistic, 120 months"]
};
function curves(s,n,sample,compact){
  const originX=compact?651:55,originY=compact?210:167;
  const col=compact?291:597,row=compact?165:193;
  d.panels[n][sample].forEach((panel,j)=>{
    const x=originX+(j%2)*col,y=originY+Math.floor(j/2)*row;
    txt(s,"WRDS panel "+(j+1),curveTitles[n][j],x,y,col-6,26,
      {size:compact?15:20,bold:true});
    const series=panel.series.map((v,k)=>({name:"z = "+penalties[k],...v}));
    // Keep the large interpolation loss visible without a full empty positive half-axis.
    const values=n===7&&j===0?series.flatMap(v=>v.y):[];
    const yScale=values.length?{min:Math.floor(Math.min(...values)/500)*500,
      max:Math.ceil(Math.max(...values)/100)*100,majorUnit:500}:{};
    scatter(s,{left:x,top:y+(compact?25:32),width:col-(compact?9:32),height:row-(compact?32:43)},
      series,curveColors,{min:n===9?-2:-1,max:3,majorUnit:1,numberFormatCode:"0"},compact,yScale);
  });
  const xx=compact?650:55,legendY=compact?545:564;
  penaltyKey(s,xx,legendY,compact);
  txt(s,"WRDS horizontal scale","Horizontal axis is log₁₀(P/T). Zero marks one feature per training month.",
    xx,legendY+(compact?24:32),compact?572:1155,31,{size:compact?14:17,color:soft});
}
function positionChart(s,sample,x,y,w,h){
  const axis=sample==="original"?{min:1930,max:2021,majorUnit:15,numberFormatCode:"0"}:
    {min:2024,max:2026,majorUnit:1,numberFormatCode:"0"};
  scatter(s,{left:x,top:y,width:w,height:h},d.positions[sample],positionColors,axis,false);
}
function omissionCharts(s,sample,compact){
  const v=d.omissions[sample],x0=compact?649:55,col=compact?289:591;
  const top=compact?218:175,height=compact?310:353;
  [["r2",compact?"R² change (pp)":"R² change (percentage points)","#447D99"],
   ["sr","Sharpe change","#A64743"]].forEach(([key,title,color],i)=>{
    const x=x0+i*col;
    txt(s,"Omission measure "+i,title,x,top,col-9,34,{size:compact?17:21,bold:true});
    registerChart();
    const labels={typeface:sans,fontSize:compact?12:15,fill:soft};
    const valueTicks=compact&&key==="sr"?{
      min:Math.floor(Math.min(...v.sr)/.05)*.05,
      max:Math.ceil(Math.max(...v.sr)/.05)*.05,
      majorUnit:.05,numberFormatCode:"0.00"
    }:{};
    s.charts.add("bar",{position:{left:x,top:top+35,width:col-11,height},
      categories:[...v.names].reverse(),series:[{name:title,values:chartData([...v[key]].reverse()),fill:color}],
      barOptions:{direction:"bar",grouping:"clustered",gapWidth:57},hasLegend:false,
      xAxis:{textStyle:labels,majorGridlines:null,tickLabelPosition:"low"},
      yAxis:{textStyle:labels,numberFormatCode:"General",majorGridlines:{style:"solid",fill:grid,width:.65},...valueTicks},
      chartFill:white,plotAreaFill:white});
  });
}
const periodNote="Historical estimates end in December 2020. The rolling fits continue through 2021–2023. The later test uses the same 24 monthly returns from January 2024 through December 2025 for each training window.";
const curvesNote="The paper plots c = P/T on a broken axis. The WRDS charts plot log10(P/T) on a continuous axis, with 0 at P=T. The color order matches each ridge penalty in the published legend. Each curve averages the performance statistic across feature draws.";
const omissionNote="Drop one predictor, refit the 12-month nonlinear model, and subtract the reduced-model statistic from the full-model statistic. Positive values indicate a loss on omission. Predictor labels follow the Goyal–Welch archive. The same historical ordering is used for both samples.";
const tableNote="Table I uses forecasts averaged over draws to measure ensemble performance. The curves in Figures 7–9 average draw-level performance statistics. These two summaries can differ.";

{
  const title="The Virtue of Complexity\nin Return Prediction",s=blank(title);
  txt(s,"Byline","Bryan Kelly, Semyon Malamud and Kangying Zhou",68,72,1147,44,{size:24});
  txt(s,"Title",title,64,135,1144,195,{font:serif,size:76});
  txt(s,"Citation","The Journal of Finance, 2024",70,355,1100,42,{size:24,color:soft});
  line(s,"Cover rule",70,445,1138);
  txt(s,"Study scope","A WRDS replication of U.S. market forecasts and a test on 2024–2025 returns",70,472,1120,107,{font:serif,size:35});
  notes(s,"Kelly, Malamud and Zhou develop a model of the tradeoff between approximating the return process more closely and estimating a larger set of coefficients. This replication checks their empirical exhibits against CRSP monthly equity returns and evaluates later return dates.",cite);
}
{
  const s=page("When does complexity improve a forecast?");
  txt(s,"Mechanism","Complexity is beneficial when it reduces model misspecification.",56,135,1164,112,{font:serif,size:43,color:accent});
  txt(s,"Tradeoff","A richer model can capture a return pattern a simpler model misses. That reduction in approximation error must outweigh the cost of estimating more coefficients.",56,260,1132,116,{size:31});
  line(s,"Method rule",56,405,1166);
  txt(s,"Model heading","What varies",56,430,543,42,{size:23,bold:true});
  txt(s,"Model","The same 15 lagged predictors enter linear ridge and a nonlinear model with up to 12,000 random features. Ridge shrinkage controls the fitted coefficients.",56,484,540,160,{size:23});
  txt(s,"Test heading","What we measure",650,430,555,42,{size:23,bold:true});
  txt(s,"Test","We fit 12-, 60- and 120-month rolling windows and average "+d.draws.toLocaleString("en-US")+" matched draws. The historical sample ends in 2020. We test the same rules on 2024–2025.",650,484,553,165,{size:23});
  notes(s,periodNote+" The number of parameters alone does not imply better forecasts. The paper's theoretical mechanism is the tradeoff between reduced approximation error and increased estimation error. The replication measures the performance patterns the theory motivates; it does not directly identify the unknown conditional return function. The forecast target is monthly CRSP S&P constituent excess return scaled by trailing volatility. Predictors use Goyal–Welch data and lagged market excess return. The updated macro vintage may incorporate later revisions. The original budget was "+d.plannedDraws.toLocaleString("en-US")+" draws.",cite);
}
{
  const s=page("Historical forecasts track the published estimates","Table I. Nonlinear ridge with 12,000 features and a ridge penalty of 1,000.");
  table(s,[["Training window","Paper R² (%)","Our R² (%)","Paper Sharpe","Our Sharpe"],...d.headline],
    [258,230,219,239,220],{top:214,hh:55,rh:69,body:30,head:21,our:[2,4],boldOur:true});
  finding(s,"The largest gap from the paper was "+d.r2gap+" percentage points for predictive R² and "+d.srgap+" for annualized timing Sharpe.",544);
  notes(s,tableNote+" Relative to linear ridge, nonlinear ridge improved historical R² at all three windows. Its timing Sharpe was higher only in the 12-month fit (0.472 versus 0.460). Published results are reported at the precision printed in Table I. The full estimates and model comparisons are in the three final tables.",cite);
}
const figTitles={
  7:"Forecast accuracy near the interpolation point",8:"Market timing as the feature set grows",
  9:"Market timing with longer training windows",10:"Market positions through 2020",
  11:"Which predictors mattered most?"
};
const contexts={
  7:"Figure 7. Twelve training months. At P/T = 1 the model has one feature per observation.",
  8:"Figure 8. Twelve training months. Each line follows one ridge penalty as the feature count rises.",
  9:"Figure 9. Information ratios and market-alpha t-statistics for 60- and 120-month training windows.",
  10:"Figure 10. Six-month moving averages of the nonlinear model’s monthly market position.",
  11:"Figure 11. Full-model performance minus performance after omitting one predictor and refitting."
};
for(const n of [7,8,9,10,11]){
  const s=page(figTitles[n],contexts[n]);sourceLabels(s,n);
  await originalImage(s,n,56,n===10?210:203,555,n<=9?372:359);
  if(n<=9){
    curves(s,n,"original",true);
    const copy={
      7:"In the paper and the replication, accuracy drops sharply near P = T under weak shrinkage.",
      8:"In both historical estimates, timing Sharpe rises as the large model adds features.",
      9:"The highest-complexity models retain positive market-relative information ratios in both training windows."
    };
    if(n===7){
      txt(s,"Scale difference","The paper plots R² as a fraction and clips the extremes. WRDS shows the full R² range in percent and the squared coefficient norm.",56,584,1170,25,{size:16,color:soft});
    } else {
      txt(s,"Published horizontal scale","The published chart breaks the horizontal axis between the low and high values of P/T.",56,584,1160,25,{size:16,color:soft});
    }
    finding(s,copy[n]);
    notes(s,curvesNote+(n===7?" Paper panel A uses a fraction and the WRDS chart reports a percentage. The published panels crop extreme estimates near P=T. The WRDS charts use the full data range and report the average squared coefficient norm.":"")+" The left panel reproduces the published figure on journal page "+pages[n]+".",cite);
  } else if(n===10){
    positionChart(s,"original",649,222,575,304);windowKey(s,717,543,true);
    txt(s,"Recessions","Gray bands on the published chart mark NBER recessions.",56,576,1100,31,{size:17,color:soft});
    finding(s,"The 12-month fit moves furthest between long and short positions. Longer training windows keep positions closer to zero.");
    notes(s,"The reported position is a six-month trailing average of the nonlinear ensemble forecast. The left figure supplies the original NBER recession shading. The right series use the historical WRDS trading months. Positive values indicate a long position.",cite);
  } else {
    omissionCharts(s,"original",true);
    const v=d.omissions.original,k=v.r2.indexOf(Math.max(...v.r2)),name=v.names[k]==="lag_excess"?"lagged market excess return":v.names[k];
    txt(s,"Measures","Bars and line in the paper correspond to the two separate WRDS measures.",56,576,1148,31,{size:17,color:soft});
    finding(s,"The largest historical accuracy loss came from removing "+name+". Our R² fell "+num(v.r2[k])+" percentage points.");
    notes(s,omissionNote+" The original figure uses the left axis for R² and the right axis for Sharpe. The replication gives each statistic its own axis.",cite);
  }
}
{
  const s=page("Linear ridge led in the two-year holdout","January 2024–December 2025. Both strategies forecast the same 24 monthly excess returns.");
  table(s,[["Training window","Nonlinear R² (%)","Linear R² (%)","Nonlinear Sharpe","Linear Sharpe"],...d.forward],
    [238,231,218,255,224],{top:213,hh:57,rh:69,body:29,head:20,our:[2,4]});
  finding(s,"Nonlinear R² was negative in all three windows. Linear ridge produced smaller forecast-error variance and a higher timing Sharpe each time.",540);
  notes(s,"Predictive R² is one minus the ratio of forecast-error variance to realized target variance. Negative R² can coexist with a positive timing Sharpe. "+periodNote,cite);
}
const postTitles={7:"Forecast errors in 2024–2025",8:"Market timing in 2024–2025",9:"Longer training windows in 2024–2025",
  10:"Market positions in 2024–2025",11:"Predictor importance in 2024–2025"};
const postContext={7:"Figure 7 extension. Twelve training months and seven levels of ridge shrinkage.",
  8:"Figure 8 extension. Risk-adjusted performance of the 12-month rolling model.",
  9:"Figure 9 extension. Sixty training months in the top row and 120 in the bottom row.",
  10:"Figure 10 extension. Each line is a six-month average of the ensemble’s monthly market position.",
  11:"Figure 11 extension. Each omission refits the same nonlinear model using the other 14 predictors."};
for(const n of [7,8,9,10,11]){
  const s=page(postTitles[n],postContext[n]);
  if(n<=9){
    curves(s,n,"post",false);
    const panel=d.panels[n].post,getEnd=j=>panel[j].series.at(-1).y.at(-1);
    const k=panel[0].series[0].x.findIndex(v=>Math.abs(v)<1e-10);
    const copy={7:"With 12 features and 12 training months, R² fell to "+num(panel[0].series[0].y[k],1)+"% at the weakest penalty (z = 0.001).",
      8:"With 12,000 features and the strongest shrinkage, the timing strategy’s annualized Sharpe was "+num(getEnd(0))+" over the 24 months.",
      9:"At 12,000 features and z = 1,000, the market-relative information ratios were "+num(getEnd(0))+" and "+num(getEnd(2))+" for the two training windows."};
    finding(s,copy[n],632);
    notes(s,curvesNote+" These curves evaluate the rolling forecasts on 2024–2025. The published paper ends in 2020.");
  } else if(n===10){
    positionChart(s,"post",58,184,1152,332);windowKey(s,301,540);
    const positive=d.long_positions.post;
    finding(s,"The 12-month strategy held a positive average position in "+positive[0]+" of the "+positive[1]+" holdout months.",600);
    notes(s,"Trailing six-month means use the observations before January 2024 when required. The three strategies use the same realized dates. Calendar year 2026 marks the end of the displayed time axis. The final observation is December 2025.");
  } else {
    omissionCharts(s,"post",false);
    const v=d.omissions.post,k=v.r2.indexOf(Math.max(...v.r2)),name=v.names[k]==="ltr"?"the long-term government bond return":v.names[k];
    finding(s,"Omitting "+name+" caused the largest loss of holdout R², "+num(v.r2[k])+" percentage points.",601);
    notes(s,omissionNote+" These comparisons are descriptive estimates based on 24 return months.");
  }
}
{
  const s=page("What can 24 months establish?","Paired differences subtract linear ridge from nonlinear ridge. R² differences are in percentage points.");
  table(s,[["Training window","Measure","Difference","95% low","95% high"],...d.intervals],
    [248,230,238,226,224],{top:186,hh:49,rh:50,body:23,head:19,our:[2]});
  const intervalsText=d.covered===6?"All six 95% intervals include zero.":d.covered+" of the six 95% intervals include zero.";
  finding(s,intervalsText+" The holdout favors linear ridge, but two years of returns leave the longer-run ranking uncertain.",572);
  notes(s,"The intervals use 4,999 paired circular block-bootstrap samples with three-month blocks. The same 24 market returns appear in every training-window comparison. Percentile intervals are conditional on the fitted forecasts and marginal across the six comparisons.");
}
const measureNames=["Predictive R² (%)","Timing Sharpe","t(mean return)","IR vs. market","t(alpha) vs. market",
  "IR vs. linear","t(alpha) vs. linear","Maximum loss","Skewness"];
const sourceKeys=["Table I, published","Original WRDS","Post-publication WRDS"];
windows.forEach((w,wi)=>{
  const s=page("Table I with "+w+" months of training","Paper and WRDS use the historical sample through 2020. The third column in each model group scores the 2024–2025 holdout.");
  const widths=[226,102,108,102,102,108,102,102,108,106];
  const headers=["Measure","Paper","WRDS","2024–25","Paper","WRDS","2024–25","Paper","WRDS","2024–25"];
  const rows=measureNames.map((m,mi)=>[m,...[0,1,2].flatMap(model=>sourceKeys.map(source=>d.full[source][wi*3+model][mi+1]))]);
  const groupStart=56+widths[0];
  ["Linear ridgeless","Linear ridge","Nonlinear ridge"].forEach((label,i)=>{
    const pos=groupStart+widths.slice(1,1+i*3).reduce((sum,v)=>sum+v,0);
    const groupWidth=widths.slice(1+i*3,4+i*3).reduce((sum,v)=>sum+v,0);
    txt(s,"Model "+i,label,pos,174,groupWidth,31,{size:21,bold:true,align:"center"});
    line(s,"Model rule "+i,pos+5,208,groupWidth-10);
  });
  table(s,[headers,...rows],widths,{top:217,hh:40,rh:39,body:18,head:17,our:[2,5,8]});
  const foot=wi===0?"The paper’s table censors ridgeless R² at <−100%. Section V.D gives −9,764%. A dash marks an inapplicable comparison.":
    "IR is the annualized information ratio. Maximum loss uses volatility-standardized strategy returns. A dash marks an inapplicable comparison.";
  txt(s,"Table note",foot,56,632,1168,49,{size:17,color:soft});
  notes(s,tableNote+" The published nonlinear estimates use 1,000 feature draws. The historical WRDS and 2024–2025 results use the same matched draws. Ridgeless uses the minimum-norm linear fit. Linear and nonlinear ridge use a penalty of 1,000. IR and alpha t-statistics are evaluated against the market and the linear timing strategy.",cite);
});
await (await PresentationFile.exportPptx(p)).save(path.join(stage,"candidate.pptx"));
await fs.writeFile(path.join(stage,"manifest.json"),JSON.stringify(manifest));
if(renderFlag==="--render"){
  await fs.mkdir(renderPath,{recursive:true});
  for(const [i,s] of p.slides.items.entries()){
    const b=await p.export({slide:s,format:"png",scale:1});
    await fs.writeFile(path.join(renderPath,"slide-"+String(i+1).padStart(2,"0")+".png"),new Uint8Array(await b.arrayBuffer()));
  }
}
