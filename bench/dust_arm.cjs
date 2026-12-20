// Reference forward kinematics uses Three.js bones, not Bob's inverse solution.
const T = require('three')
const fs = require('node:fs')
const assert = require('node:assert/strict')
const {spawnSync} = require('node:child_process')
const {join} = require('node:path')
const tmp = fs.mkdtempSync(join(require('node:os').tmpdir(),'bob-arm-'))
const obj = join(tmp,'arm.obj')
assert.equal(T.REVISION,'180')
let count=0, maxError=0, rejects=0
function run(code, error) {
    const args=['eval','--json',...(error?[]:['--out',obj]),'-']
    const p=spawnSync(process.argv[2],args,{input:code+'\n',encoding:'utf8',timeout:5000})
    assert.ifError(p.error)
    const result=JSON.parse(p.stdout)
    if(error){
        assert.equal(result.ok,false,code)
        assert.match(result.error,error)
        rejects++
        return
    }
    assert(result.ok && p.status===0,JSON.stringify(result)+code)
    assert(result.parts.arm.watertight)
    const points=fs.readFileSync(obj,'utf8').split('\n').filter(v=>v.startsWith('v '))
        .map(v=>new T.Vector3(...v.trim().split(/\s+/).slice(1).map(Number)))
    fs.unlinkSync(obj)
    return points
}
function chain(l,m,a,b){
    const root=new T.Bone(), elbow=new T.Bone(), wrist=new T.Bone()
    root.rotation.z=T.MathUtils.degToRad(a)
    elbow.position.x=l
    elbow.rotation.z=T.MathUtils.degToRad(b)
    wrist.position.x=m
    root.add(elbow)
    elbow.add(wrist)
    root.updateMatrixWorld(true)
    return [root,elbow,wrist]
}
function compare(points,expected){
    assert.equal(points.length,expected.length)
    for(const v of points){
        const i=expected.findIndex(e=>e.distanceTo(v)<1e-7)
        assert(i>=0,'unmatched vertex '+v.toArray())
        maxError=Math.max(maxError,expected.splice(i,1)[0].distanceTo(v))
        count++
    }
}
function sample(l,m,a,b,held){
    const [root,elbow,wrist]=chain(l,m,a,b)
    const target=wrist.getWorldPosition(new T.Vector3())
    const x=+target.x.toFixed(11),y=+target.y.toFixed(11)
    const limits=b>0?'(5,150)':'(-150,-5)'
    const bend=held?0:Math.sign(b)
    const code=[
        'q = ik2('+[x,y,l,m]+',shoulder=(-120,120),elbow='+limits+',bend='+bend+')',
        'tip = cyl(0.15,0.6,segs=12,at=('+m+',0,0))',
        'lower = node(box('+m+',0.2,0.1,at=('+(m/2)+',0,0.1)),tip,position=('+l+',0,0),rotation=(0,0,q[1]))',
        'arm = bake(node(box('+l+',0.3,0.1,at=('+(l/2)+',0,-0.1)),lower,rotation=(0,0,q[0])))'
    ].join('\n')
    const expected=[]
    for(const [bone,len,w,z] of [[root,l,0.3,-0.1],[elbow,m,0.2,0.1]])
        for(const u of [0,len]) for(const v of [-w/2,w/2]) for(const h of [-0.05,0.05])
            expected.push(bone.localToWorld(new T.Vector3(u,v,z+h)))
    for(let i=0;i<12;i++) for(const z of [-0.3,0.3]){
        const angle=i*Math.PI/6
        expected.push(wrist.localToWorld(new T.Vector3(0.15*Math.cos(angle),0.15*Math.sin(angle),z)))
    }
    const points=run(code)
    const cap=points.filter(p=>p.z>0.25)
    assert.equal(cap.length,12)
    const center=cap.reduce((acc,v)=>acc.add(v),new T.Vector3()).divideScalar(12)
    assert(Math.hypot(center.x-x,center.y-y)<1e-7)
    compare(points,expected)
    const prompt='Bob code only. Solve planar IK from origin for wrist XY ('+[x,y]+'), link lengths '+l+' and '+m+
        ', shoulder limits (-120,120), elbow limits '+limits+' degrees and bend='+bend+
        '. Bake arm with local +X box links of width 0.3 and 0.2, thickness 0.1, centered at Z -0.1 and 0.1. Use a 12-sided wrist cylinder radius 0.15 height 0.6 centered at Z 0.'
    return JSON.stringify({messages:[{role:'user',content:prompt},{role:'assistant',content:code}]})
}
function probe(args,a,b){
    const code='q=ik2('+args+')\narm=box(1,1,1,at=(q[0],q[1],0))'
    const pts=run(code)
    const c=pts.reduce((v,p)=>v.add(p),new T.Vector3()).divideScalar(pts.length)
    assert(Math.hypot(c.x-a,c.y-b)<1e-6,args+' got '+c.toArray())
}
try{
    probe('1,1,1,1,bend=1',0,90)
    probe('1,1,1,1,bend=-1',90,-90)
    probe('1,1,1,1,shoulder=(90,90),elbow=(-90,-90)',90,-90)
    probe('5,0,3,2',0,0)
    probe('1,0,3,2',0,180)
    probe('0,0,2,2,shoulder=(30,60)',30,180)
    probe('-5,0,3,2,shoulder=(-180,-180)',-180,0)
    for(const [args,msg] of [['6,0,3,2',/unreachable/],['0,0,3,2',/unreachable/],
        ['1,1,1,1,shoulder=(10,20)',/joint limits/],['1,1,1,1,bend=1,elbow=(-150,0)',/joint limits/],
        ['1,1,1,1,bend=2',/bend/],['1,1,0,1',/lengths/],['1,1,1,1,elbow=(45,-45)',/elbow/],
        ['1,1,1,1,shoulder=(1,2,3)',/shoulder/],['1,1,1,1,x=1',/position/]])
        run('q=ik2('+args+')',msg)
    const rows={train:[],eval:[]}
    for(const [l,m] of [[3,2],[4,3],[2,3],[2,2]])
        for(const a of [-90,-45,0,45,90]) for(const b of [-120,-60,-30,30,60,120])
            rows.train.push(sample(l,m,a,b,false))
    for(const [l,m] of [[3.5,2.5],[2,4]])
        for(const a of [-101,-56,-13,21,67,104]) for(const b of [-137,-41,41,137])
            rows.eval.push(sample(l,m,a,b,true))
    fs.mkdirSync('.dust-out',{recursive:true})
    for(const [split,records] of Object.entries(rows)){
        assert.equal(new Set(records).size,records.length)
        fs.writeFileSync('.dust-out/arm-'+split+'.jsonl',records.join('\n')+'\n')
        console.log(split,records.length)
    }
    console.log({count,maxError,rejects})
} finally {
    fs.rmSync(tmp,{recursive:true,force:true})
}
