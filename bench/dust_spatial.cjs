// Three.js r180 forward kinematics and OBJ checks for the spatial solver.
const T = require('three')
const fs = require('node:fs')
const assert = require('node:assert/strict')
const {spawnSync} = require('node:child_process')
const {join} = require('node:path')
const tmp = fs.mkdtempSync(join(require('node:os').tmpdir(),'bob-ik3-'))
const obj = join(tmp,'pose.obj')
const tuple = a=>'('+a.join(',')+')'
assert.equal(T.REVISION,'180')
let maxError=0, vertices=0, samples=0, maxDelta=0
function run(code, fail) {
    const p = spawnSync(process.argv[2],['eval','--json',...(fail?[]:['--out',obj]),'-'],
        {input:code+'\n',encoding:'utf8',timeout:5000})
    assert.ifError(p.error)
    const r=JSON.parse(p.stdout)
    if(fail) {
        assert.equal(r.ok,false,code)
        assert.match(r.error,fail)
        return
    }
    assert(r.ok && p.status===0,JSON.stringify(r)+code)
    const points=fs.readFileSync(obj,'utf8').split('\n').filter(v=>v.startsWith('v '))
        .map(v=>new T.Vector3(...v.trim().split(/\s+/).slice(1).map(Number)))
    fs.unlinkSync(obj)
    return points
}
function chain([yaw,pitch,bend],l,m) {
    const base=new T.Bone(), upper=new T.Bone(), lower=new T.Bone(), wrist=new T.Bone()
    base.rotation.z=T.MathUtils.degToRad(yaw)
    upper.rotation.y=-T.MathUtils.degToRad(pitch)
    lower.position.x=l
    lower.rotation.y=-T.MathUtils.degToRad(bend)
    wrist.position.x=m
    base.add(upper)
    upper.add(lower)
    lower.add(wrist)
    base.updateMatrixWorld(true)
    return [upper,lower,wrist.getWorldPosition(new T.Vector3())]
}
function check(a,b) {
    const error=a.distanceTo(b)
    assert(error<1e-7,JSON.stringify({a,b,error}))
    maxError=Math.max(maxError,error)
}
function center(points) {
    assert.equal(points.length,8)
    return points.reduce((s,p)=>s.add(p),new T.Vector3()).divideScalar(8).toArray()
}
function sample(l,m,q){
    const [upper,lower,end]=chain(q,l,m)
    const goal=tuple(end.toArray().map(v=>+v.toFixed(11)))
    const prev=tuple([q[0]-4,q[1]+2,q[2]-3])
    const limits=q[2]>0?'(5,155)':'(-155,-5)'
    const code=[
        'q = ik3('+goal+','+l+','+m+',previous='+prev+',elbow='+limits+',max_step=12)',
        'lower = node(box('+m+',0.2,0.3,at=('+(m/2)+',0,0)),position=('+l+',0,0),rotation=(0,-q[2],0))',
        'arm = bake(node(box('+l+',0.4,0.5,at=('+(l/2)+',0,0)),lower,rotation=(0,-q[1],q[0])))'
    ].join('\n')
    const actual=run(code)
    assert.equal(actual.length,16)
    for(const [bone,len,w,h] of [[upper,l,.2,.25],[lower,m,.1,.15]])
        for(const x of [0,len]) for(const y of [-w,w]) for(const z of [-h,h]){
            const v=bone.localToWorld(new T.Vector3(x,y,z))
            const i=actual.findIndex(p=>p.distanceTo(v)<1e-7)
            assert(i>=0,code)
            check(v,actual.splice(i,1)[0])
            vertices++
        }
    const prompt='Bob code only. Use ik3 for wrist '+goal+', lengths '+l+' and '+m+
        ', previous yaw/pitch/elbow '+prev+', elbow limits '+limits+', max step 12 degrees. Bake arm using local +X boxes with YZ sizes (0.4,0.5) and (0.2,0.3).'
    return JSON.stringify({messages:[{role:'user',content:prompt},{role:'assistant',content:code}]})
}
function path(goals,prev,step,l=4,m=3,records=null) {
    const initial=tuple(prev)
    const call='qs=ik3_path(['+goals.map(tuple).join(',')+'],'+l+','+m+',previous='+tuple(prev)+',max_step='+step+')'
    const probes=goals.map((_,i)=>'box(0.1,0.1,0.1,at=qs['+i+'])')
    const points=run(call+'\narm=group('+probes.join(',')+')')
    assert.equal(points.length,goals.length*8)
    for(const [i,g] of goals.entries()){
        const q=center(points.splice(0,8))
        const delta=Math.max(...q.map((x,j)=>Math.abs(x-prev[j])))
        assert(delta<=step+1e-7,JSON.stringify({q,prev}))
        maxDelta=Math.max(maxDelta,delta)
        check(chain(q,l,m)[2],new T.Vector3(...g))
        prev=q
        samples++
    }
    if (records) {
        const prompt='Bob code only. Assign qs to the continuous ik3_path for ['+goals.map(tuple).join(',')+
            '], links '+l+' and '+m+', previous yaw/pitch/elbow '+initial+', maximum step '+step+' degrees.'
        records.push(JSON.stringify({messages:[{role:'user',content:prompt},{role:'assistant',content:call}]}))
    }
    return prev
}
try{
    const rows={train:[],eval:[]}
    for(const [l,m] of [[4,3],[3,2],[2,3]])
        for(const yaw of [-130,-40,20,105]) for(const pitch of [-35,10,65])
            for(const e of [-105,-45,45,105]) rows.train.push(sample(l,m,[yaw,pitch,e]))
    for(const [l,m] of [[3.5,2],[2,4]])
        for(const yaw of [-186,-179,179,186]) for(const pitch of [23,81])
            for(const e of [-122,-32,32,122]) rows.eval.push(sample(l,m,[yaw,pitch,e]))
    for (const held of [false,true]) {
        for(const yaw of (held?[171,-171]:[-115,-45,35,95]))
            for(const pitch of [15,40,65]) for(const e of [-70,70]) for(const dir of [-1,1]) {
                const [l,m]=held?[3.5,2.5]:[4,3]
                const goals=Array.from({length:held?7:5},(_,i)=>chain(
                    [yaw+dir*4*i,pitch+2*i,e-i],l,m)[2].toArray().map(x=>+x.toFixed(10)))
                path(goals,[yaw,pitch,e],8,l,m,held?rows.eval:rows.train)
            }
    }
    const circle=Array.from({length:97},(_,i)=>{
        const u=2*Math.PI*i/96
        return [4.45*Math.cos(u),4.45*Math.sin(u),2+1.3*Math.sin(2*u)]
    })
    assert(Math.abs(path(circle,[0,64,-95],15)[0]-360)<1e-7)
    path([[.1,0,5],[0,0,5],[-.1,0,5]],[0,52,90],10)
    path([[6.99,0,0],[7,0,0],[6.99,0,0]],[0,-2,6],10)
    path([[0,0,0]],[71,20,180],1,2,2)
    path([[0,0,7]],[72,90,0],1)
    const bad=[
        ['ik3((8,0,0),4,3)',/unreachable/],
        ['ik3((0,0,0),4,3)',/unreachable/],
        ['ik3((4,3,0),4,3,elbow=(0,10))',/joint/],
        ['ik3((0,7,0),4,3,yaw=(-20,20))',/joint/],
        ['ik3((0,0,7),4,3,pitch=(0,30))',/joint/],
        ['ik3_path([(7,0,0),(0,7,0)],4,3,max_step=5)',/sample 1/],
        ['ik3((7,0,0),4,3,max_step=0)',/positive/],
        ['ik3_path([],4,3)',/nonempty/],
        ['ik3((7,0),4,3)',/triple/],
        ['ik3((7,0,0),0,3)',/lengths/]]
    for(const [call,err] of bad) run('q='+call,err)
    fs.mkdirSync('.dust-out',{recursive:true})
    for(const [split,list] of Object.entries(rows)){
        assert.equal(new Set(list).size,list.length)
        fs.writeFileSync('.dust-out/spatial-'+split+'.jsonl',list.join('\n')+'\n')
        console.log(split,list.length)
    }
    console.log({vertices,samples,maxError,maxDelta,rejected:bad.length})
} finally {
    fs.rmSync(tmp,{recursive:true,force:true})
}
