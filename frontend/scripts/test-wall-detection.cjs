const {test}=require("node:test")
const assert=require("node:assert/strict")
const fs=require("node:fs")
const path=require("node:path")
const ts=require("typescript")
const mod={}
new Function("exports",ts.transpileModule(fs.readFileSync(path.join(__dirname,"../app/wall-detection.ts"),"utf8"),{compilerOptions:{module:ts.ModuleKind.CommonJS}}).outputText)(mod)
function drawing(){
 const w=600,h=450,pixels=new Uint8ClampedArray(w*h*4).fill(255)
 function rect(x,y,width,height){for(let j=y;j<y+height;j++)for(let i=x;i<x+width;i++){const k=(j*w+i)*4;pixels[k]=pixels[k+1]=pixels[k+2]=25}}
 return {pixels,rect,w,h}
}
test("walls are mapped in metres and a doorway remains open",()=>{
 const {pixels,rect,w,h}=drawing()
 rect(100,0,8,180)
 rect(0,180,135,8);rect(185,180,150,8)
 rect(400,250,8,100)
 // Disconnected lettering should not become a continuous wall.
 for(let x=200;x<300;x+=12)rect(x,70,7,12)
 const walls=mod.detectWalls(pixels,w,h,12,9,"concrete")
 assert.equal(walls.length,4)
 const vertical=walls.filter(s=>s.a[0]===s.b[0])
 assert.equal(vertical.length,2)
 assert(Math.abs(vertical[0].a[0]-2.07)<.01)
 const horizontal=walls.filter(s=>s.a[1]===s.b[1])
 assert.equal(horizontal.length,2)
 assert(horizontal[0].b[0]<3 && horizontal[1].a[0]>3.6)
 assert(walls.every(s=>s.material==="concrete" && s.thickness>.1))
 const scaled=mod.detectWalls(pixels,w,h,6,4.5)
 assert.equal(scaled.length,4)
 assert.equal(scaled[0].b[0],walls[0].b[0]/2)
})
test("blank, transparent and filled images produce no walls",()=>{
 const {pixels,w,h}=drawing()
 assert.deepEqual(mod.detectWalls(pixels,w,h,12,9),[])
 assert.deepEqual(mod.detectWalls(new Uint8ClampedArray(pixels.length),w,h,12,9),[])
 for(let i=0;i<pixels.length;i+=4)pixels[i]=pixels[i+1]=pixels[i+2]=0
 assert.deepEqual(mod.detectWalls(pixels,w,h,12,9),[])
})
