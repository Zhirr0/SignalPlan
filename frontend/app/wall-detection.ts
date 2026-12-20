/** Extract long horizontal/vertical strokes from a clean floor-plan raster. */
export type DetectedWall={a:number[];b:number[];material:string;thickness:number}
type Stroke={start:number;end:number;low:number;high:number}
export function detectWalls(data:Uint8ClampedArray,w:number,h:number,width:number,height:number,material="brick"){
  const ink=new Uint8Array(w*h)
  for(let i=0;i<ink.length;i++){
    const k=i*4,alpha=data[k+3]/255
    const light=(.2126*data[k]+.7152*data[k+1]+.0722*data[k+2])*alpha+255*(1-alpha)
    ink[i]=light<145?1:0
  }
  const walls:DetectedWall[]=[]
  for(const vertical of [false,true]){
    const along=vertical?h:w,across=vertical?w:h
    const minimum=Math.max(20,Math.ceil(along*.045))
    const bands:Stroke[]=[]
    let active:Stroke[]=[]
    for(let row=0;row<across;row++){
      const runs:{start:number;end:number}[]=[]
      let start=-1
      for(let x=0;x<=along;x++){
        const hit=x<along&&ink[vertical?x*w+row:row*w+x]
        if(hit&&start<0)start=x
        if(!hit&&start>=0){if(x-start>=minimum)runs.push({start,end:x-1});start=-1}
      }
      const next:Stroke[]=[]
      for(const run of runs){
        const match=active.find(s=>Math.abs(s.start-run.start)<=3&&Math.abs(s.end-run.end)<=3)
        if(match){active=active.filter(s=>s!==match);match.high=row;next.push(match)}
        else next.push({...run,low:row,high:row})
      }
      bands.push(...active);active=next
    }
    bands.push(...active)
    for(const s of bands){
      const thick=s.high-s.low+1
      // Text and filled regions do not have the proportions of a wall stroke.
      if(thick<2||thick>across*.045||s.end-s.start<thick*4)continue
      const mid=(s.low+s.high)/2
      const point=(v:number)=>vertical?[mid/w*width,v/h*height]:[v/w*width,mid/h*height]
      const a=point(s.start),b=point(s.end)
      if(Math.hypot(a[0]-b[0],a[1]-b[1])<.45)continue
      walls.push({a,b,material,thickness:Math.min(1,Math.max(.02,thick/across*(vertical?width:height)))})
    }
  }
  return walls
}

export function readFloorPlan(img:HTMLImageElement,width:number,height:number,material:string){
  const factor=Math.min(1,1200/Math.max(img.naturalWidth,img.naturalHeight))
  const canvas=document.createElement("canvas")
  canvas.width=Math.max(1,Math.round(img.naturalWidth*factor))
  canvas.height=Math.max(1,Math.round(img.naturalHeight*factor))
  const ctx=canvas.getContext("2d",{willReadFrequently:true})
  if(!ctx)throw Error("Unable to read this floor-plan image")
  ctx.fillStyle="white";ctx.fillRect(0,0,canvas.width,canvas.height)
  ctx.drawImage(img,0,0,canvas.width,canvas.height)
  return detectWalls(ctx.getImageData(0,0,canvas.width,canvas.height).data,canvas.width,canvas.height,width,height,material)
}
