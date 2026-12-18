"use client";
import {useEffect,useRef,useState} from "react";
import gsap from "gsap";
import {useGSAP} from "@gsap/react";
gsap.registerPlugin(useGSAP);
import initial from "../examples/apartment.json";
type Plan=typeof initial & {excluded?:number[][][]};
type Stats={coverage:number;dead_zones:number;priority_coverage:number;mean_rssi:number;score:number};
type Prediction={map:(number|null)[];size:number;stats:Stats;source:string};
type Choice={router:number[];cell:number};
const colors=["#e97966","#eda86c","#d9d887","#a7d69d","#5fbba8","#247d84"];
function tint(v:number){const n=Math.max(0,Math.min(4.999,(v+90)/60*5)),i=Math.floor(n),f=n-i;const rgb=(s:string)=>[1,3,5].map(x=>parseInt(s.slice(x,x+2),16));const a=rgb(colors[i]),b=rgb(colors[i+1]);return `rgb(${a.map((v,j)=>Math.round(v+(b[j]-v)*f)).join(",")})`}
export default function Home(){
 const motionRoot=useRef<HTMLElement>(null);
 useGSAP(()=>{const media=gsap.matchMedia();media.add("(prefers-reduced-motion: no-preference)",()=>{gsap.from(".intro, .toolbar, .drawing, .aside-heading, fieldset",{y:14,autoAlpha:0,duration:.65,stagger:.07,ease:"power2.out"})});return()=>media.revert()}, {scope:motionRoot});
 const [ai,setAi]=useState(false);const [plan,setPlan]=useState<Plan>(initial),[prediction,setPrediction]=useState<Prediction|null>(null),[error,setError]=useState(""),[busy,setBusy]=useState(false),[ready,setReady]=useState(false),[connected,setConnected]=useState(false),[choices,setChoices]=useState<Choice[]>([]),[before,setBefore]=useState<Stats|null>(null),[runtime,setRuntime]=useState(""),[mode,setMode]=useState("router"),[material,setMaterial]=useState("brick"),[start,setStart]=useState<number[]|null>(null),[image,setImage]=useState(""),[drawHeat,setDrawHeat]=useState(true);
 useGSAP(()=>{const media=gsap.matchMedia();media.add("(prefers-reduced-motion: no-preference)",()=>{if(choices.length)gsap.from(".recommendations button",{y:10,autoAlpha:0,duration:.4,stagger:.07,ease:"power2.out"})});return()=>media.revert()},{scope:motionRoot,dependencies:[choices],revertOnUpdate:true});
 const canvas=useRef<HTMLCanvasElement>(null),svg=useRef<SVGSVGElement>(null),requestId=useRef(0),currentPlan=useRef(plan);currentPlan.current=plan;
 async function call(path:string,data?:unknown,signal?:AbortSignal){const r=await fetch("/api/"+path,{method:data?"POST":"GET",headers:{"Content-Type":"application/json"},body:data?JSON.stringify(data):undefined,signal});const json=await r.json();if(!r.ok)throw new Error(typeof json.detail==="string"?json.detail:JSON.stringify(json.detail));return json}
 useEffect(()=>{call("health").then(h=>{setReady(h.model_ready);setAi(h.model_ready);setConnected(true)}).catch(()=>setError("Start the Python backend to calculate coverage."))},[]);
 useEffect(()=>{const ctrl=new AbortController(),id=++requestId.current;setPrediction(null);setError("");const timer=setTimeout(()=>{call("predict",plan,ctrl.signal).then(d=>{if(id===requestId.current){setPrediction(d);setConnected(true)}}).catch(e=>{if(e.name!=="AbortError")setError(e.message)})},180);return()=>{clearTimeout(timer);ctrl.abort()}},[plan]);
 useEffect(()=>{const el=canvas.current;if(!el||!prediction)return;el.width=prediction.size;el.height=prediction.size;const ctx=el.getContext("2d")!;ctx.clearRect(0,0,el.width,el.height);prediction.map.forEach((v,i)=>{if(v!==null){ctx.fillStyle=tint(v);ctx.fillRect(i%prediction.size,Math.floor(i/prediction.size),1,1)}})},[prediction]);
 function edit(changes:Partial<Plan>){setPlan(p=>({...p,...changes}));setChoices([]);setBefore(null);setStart(null)}
 function resize(axis:"width"|"height",value:number){if(!Number.isFinite(value)||value<2||value>16)return;const sx=axis==="width"?value/plan.width:1,sy=axis==="height"?value/plan.height:1;const scale=(p:number[])=>[p[0]*sx,p[1]*sy];edit({[axis]:value,boundary:plan.boundary.map(scale),router:scale(plan.router),excluded:plan.excluded?.map(poly=>poly.map(scale)),priority:plan.priority.map(scale),walls:plan.walls.map(w=>({...w,a:scale(w.a),b:scale(w.b)}))})}
 function point(e:React.MouseEvent<SVGSVGElement>){if(busy)return;const r=svg.current!.getBoundingClientRect();const p=[Math.round((e.clientX-r.left)/r.width*plan.width*10)/10,Math.round((e.clientY-r.top)/r.height*plan.height*10)/10];if(mode==="router"){edit({router:p})}else if(start&&mode==="exclude"){
 const [x,y]=start;if(x!==p[0]&&y!==p[1])edit({excluded:[...(plan.excluded||[]),[start,[p[0],y],p,[x,p[1]]]]});setStart(null)
 }else if(start){if(Math.hypot(p[0]-start[0],p[1]-start[1])>.1)edit({walls:[...plan.walls,{a:start,b:p,material,thickness:material==="concrete"?.2:.15}]});setStart(null)}else setStart(p)}
 const [surveyPriority,setSurveyPriority]=useState("");
 const [radioAdjustment,setRadioAdjustment]=useState(false);
 async function optimize(file?:File,geometry=false){
 setBusy(true);setError("");const snapshot=plan
 try{
 const payload={...snapshot,router:null}
 let result
 if(file){
   const [header,...lines]=(await file.text()).trim().split(/\r?\n/)
   if(header.trim().toLowerCase()!=="x,y,r1,r2,r3,r4")throw Error("Survey header must be x,y,r1,r2,r3,r4")
   const samples=lines.map((line,i)=>{
     const values=line.split(",").map(s=>s.trim())
     if(values.length!==6||values.some(v=>!v||!Number.isFinite(Number(v))))throw Error("Check survey row "+(i+2))
     return values.map(Number)
   })
   result=await call("survey",{plan:payload,samples,priority_receiver:surveyPriority?Number(surveyPriority):null})
 }else{
   result=await call(geometry?"experimental/plan?radio="+radioAdjustment:ai?"recommend":"optimize",payload)
 }
 if(currentPlan.current!==snapshot)return
 setChoices(result.results);setBefore(prediction?.stats||null)
 setRuntime(result.source+" · "+result.candidates+" available spots · "+result.seconds+"s")
 setPlan({...snapshot,router:result.results[0].router})
 }catch(e){setError((e as Error).message)}finally{setBusy(false)}
 }
 function save(){const url=URL.createObjectURL(new Blob([JSON.stringify(plan,null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=url;a.download="signalplan-home.json";a.click();URL.revokeObjectURL(url)}
 function load(file:File){file.text().then(s=>{try{const p=JSON.parse(s);if(!Array.isArray(p.walls)||!Array.isArray(p.boundary)||!Array.isArray(p.router)||!p.width||!p.height)throw Error("Invalid floor plan file");edit({...initial,...p,method:"physics"});setImage("")}catch(e){setError((e as Error).message)}})}
 const stats=prediction?.stats;
 return <main ref={motionRoot}>
 <header><a className="brand" href="/">◉ <span>SignalPlan</span></a><span className="headerline"/><span className="project">The Courtyard Apartment <small>LOCAL STUDY / 01</small></span><div className="header-right"><span className="status"><i className={connected?"live":""}/>{connected?(ready?"AI checkpoint loaded":"Physics ready"):"Connecting"}</span><button onClick={save}>Export plan ↗</button></div></header>
 <div className="layout"><section className="workspace"><div className="intro"><div className="eyebrow">A LITTLE MOVE. A BETTER CONNECTION.</div><h1>Where should the router go?</h1><p>Set the radio parameters and mark any areas where installation is off limits.</p></div>
 <div className="toolbar"><div className="tabs"><button className={mode==="router"?"active":""} onClick={()=>{setMode("router");setStart(null)}}>↖ Move router</button><button className={mode==="exclude"?"Click opposite corners of a blocked area":mode==="wall"?"active":""} onClick={()=>setMode("wall")}>＋ Draw wall</button><button className={mode==="exclude"?"active":""} onClick={()=>{setMode("exclude");setStart(null)}}>Exclude area</button></div><button onClick={()=>edit({excluded:[]})}>Clear exclusions</button><button onClick={()=>edit({priority:plan.priority.length?[]:initial.priority.map(([x,y])=>[x*plan.width/14,y*plan.height/10])})}>{plan.priority.length?"Remove priority":"Prioritize top right"}</button><select aria-label="Wall material" value={material} onChange={e=>setMaterial(e.target.value)}>{["brick","concrete","wood","glass"].map(x=><option key={x}>{x}</option>)}</select><button onClick={()=>edit({walls:plan.walls.slice(0,-1)})}>Undo wall</button><button onClick={()=>setDrawHeat(!drawHeat)}>{drawHeat?"Hide":"Show"} heatmap</button></div>
 <div className="drawing"><div className="canvas-top"><span>FLOOR 01 <b> / {plan.width} × {plan.height} m</b></span><span>{mode==="exclude"?"Click opposite corners of a blocked area":mode==="wall"?(start?"Click the wall endpoint":"Click two endpoints to draw a wall"):"Click to preview a location or request a recommendation"}</span></div>
 <div className="floor" style={{aspectRatio:plan.width/plan.height}}>
 {image&&<img className="trace" src={image} alt="Tracing background"/>}
 <canvas ref={canvas} style={{opacity:drawHeat&&prediction?.map?.length ? .82:0}}/>
 <svg ref={svg} viewBox={`0 0 ${plan.width} ${plan.height}`} preserveAspectRatio="none" onClick={point}>
 <polygon points={plan.boundary.map(p=>p.join(",")).join(" ")} fill="none" stroke="#253b3a" strokeWidth=".18"/>
 {plan.excluded?.map((poly,i)=><polygon key={i} points={poly.map(p=>p.join(",")).join(" ")} stroke="#b54b32" strokeWidth=".05" fill="#c9423260"/>)}
 {plan.priority.length>2&&<polygon points={plan.priority.map(p=>p.join(",")).join(" ")} fill="#ffffff18" stroke="#ffffffaa" strokeDasharray=".12 .12" strokeWidth=".04"/>}
 {plan.walls.map((w,i)=><line key={i} x1={w.a[0]} y1={w.a[1]} x2={w.b[0]} y2={w.b[1]} stroke={w.material==="glass"?"#82bec8":"#253b3a"} strokeWidth={w.thickness} strokeLinecap="square"/>)}
 {plan.width===14&&plan.height===10&&<g className="roomlabels" textAnchor="middle" fill="#203c3b"><text x="3" y="2">Bedroom</text><text x="10" y="2">Office{plan.priority.length>0&&<tspan x="10" dy=".38" fontSize=".2">PRIORITY ROOM</tspan>}</text><text x="3" y="5.5">Kitchen</text><text x="3" y="8.4">Dining</text><text x="8" y="7">Living room</text></g>}
 {choices.map((r,i)=><g key={i} opacity=".8"><circle cx={r.router[0]} cy={r.router[1]} r=".24" fill="#fff" stroke="#336e60" strokeWidth=".04"/><text x={r.router[0]} y={r.router[1]+.08} textAnchor="middle" fontSize=".22">{i+1}</text></g>)}
 <circle cx={plan.router[0]} cy={plan.router[1]} r=".5" fill="#fff3" stroke="#fff9" strokeWidth=".03"/><circle cx={plan.router[0]} cy={plan.router[1]} r=".3" fill="#284f46" stroke="white" strokeWidth=".07"/><text x={plan.router[0]} y={plan.router[1]+.08} textAnchor="middle" fill="white" fontSize=".25">⌁</text>
 {start&&<circle cx={start[0]} cy={start[1]} r=".12" fill="#e97146"/>}
 </svg></div>
 <div className="legend"><span>Weaker</span><i/><span>Stronger</span><b>−90 to −30 dBm</b></div></div>
 <div className="footnotes"><span>● {prediction?.source||"Waiting for prediction"}</span><span>2D simulation · one floor · one router</span></div>
 {error&&<div role="alert" className="error">{error}</div>}
 <div className="utility"><label className="filebutton">Import JSON<input type="file" accept=".json" onChange={e=>e.target.files?.[0]&&load(e.target.files[0])}/></label><label className="filebutton">Trace an image<input type="file" accept="image/*" onChange={e=>{const f=e.target.files?.[0];if(f){const reader=new FileReader();reader.onload=()=>setImage(String(reader.result));reader.readAsDataURL(f)}}}/></label><button onClick={()=>{edit(initial);setImage("")}}>Reset sample</button><label>Width <input type="number" min="2" max="16" value={plan.width} onChange={e=>resize("width",Number(e.target.value))}/> m</label><label>Height <input type="number" min="2" max="16" value={plan.height} onChange={e=>resize("height",Number(e.target.value))}/> m</label></div></section>
 <aside><div className="aside-heading"><span className="eyebrow">YOUR NETWORK</span><h2>Router settings</h2></div><fieldset disabled={busy}><label>Placement method</label><div className="tabs full"><button className={!ai?"active":""} onClick={()=>{setAi(false);edit({})}}>Physics search</button><button disabled={!ready} className={ai?"active":""} onClick={()=>{setAi(true);edit({})}}>AI placement</button></div>
 {!ready&&<p className="aside-note">AI placement is unavailable until a trained checkpoint is loaded.</p>}
 <label>Frequency band</label><div className="bands">{[2.4,5,6].map(f=><button className={plan.frequency===f?"chosen":""} key={f} onClick={()=>edit({frequency:f})}>{f} GHz</button>)}</div>
 <label>Transmit power <b>{plan.tx_power} dBm</b></label><input aria-label="Transmit power" type="range" min="10" max="30" value={plan.tx_power} onChange={e=>edit({tx_power:+e.target.value})}/>
 <label>Antenna gain <b>{plan.gain} dBi</b></label><input aria-label="Antenna gain" type="range" min="0" max="10" value={plan.gain} onChange={e=>edit({gain:+e.target.value})}/>
 <button className="optimize" disabled={busy||!connected} onClick={()=>optimize()}>{busy?"Testing positions…":ai?"Recommend router location":"Run physics search"}</button>
 <details><summary>Experimental placement</summary>
 <label><input type="checkbox" checked={radioAdjustment} onChange={e=>{setRadioAdjustment(e.target.checked);setChoices([])}}/> Adjust for band, power and gain</label>
 <button className="optimize" disabled={busy||!connected} onClick={()=>optimize(undefined,true)}>Try experimental geometry AI</button>
 <small>Uses distances and wall crossings. Radio adjustments are estimates. Wall materials are ignored.</small>
 </details>
 <details><summary>Compare measured locations</summary>
 <p className="aside-note">Use a CSV with columns x,y,r1,r2,r3,r4. Repeat each router position in metres with signal readings from the same four receivers. The map remains a physics estimate.</p>
 <label>Survey priority<select value={surveyPriority} onChange={e=>{setSurveyPriority(e.target.value);setChoices([])}}>
 <option value="">All receivers</option>{[1,2,3,4].map(n=><option key={n} value={n}>Receiver {n}</option>)}</select></label>
 <label className="filebutton">Rank survey CSV<input type="file" accept=".csv" onChange={e=>{const f=e.target.files?.[0];e.target.value="";if(f)void optimize(f)}}/></label>
 </details></fieldset>
 <div className="results"><span className="eyebrow">THE CURRENT PICTURE</span><div className="coverage">{stats?Math.round(stats.coverage):"—"}<small>%</small></div><p>of your home above −67 dBm</p><div className="bar"><i style={{width:`${stats?.coverage||0}%`}}/></div><div className="statgrid"><div><b>{stats?Math.round(stats.mean_rssi):"—"} <small>dBm</small></b><span>Average signal</span></div><div><b>{stats?Math.round(stats.dead_zones):"—"}<small>%</small></b><span>Dead-zone area</span></div></div><div className="priority"><div><b>{plan.priority.length?"Priority area enabled":"Whole-home coverage"}</b><p>{plan.priority.length?"The outlined area receives 30% of the placement score.":"All rooms have equal weight per square metre."}</p></div></div></div>
 {choices.length>0&&<div className="recommendations"><h3>{runtime.startsWith("Measured")?"Survey recommendations":runtime.startsWith("Experimental")||ai?"AI recommendations":"Physics recommendations"}</h3><p>{runtime}</p>{choices.map((r,i)=><button key={i} onClick={()=>setPlan(p=>({...p,router:r.router}))}><span className="rank">{i+1}</span><span><b>{r.router.map(v=>v.toFixed(1)).join(", ")} m</b><small>{i===0?"Recommended":"Alternative"}</small></span><span>↗</span></button>)}{before&&<p>Original coverage {before.coverage}%. Map values use the physics estimate.</p>}</div>}
 <div className="aside-note"><b>A small experiment in better placement.</b><p>These are simulated signal estimates. Real walls, interference and receivers can change the result.</p></div></aside></div></main>
}
