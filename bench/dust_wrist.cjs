// Three.js r180 forward kinematics and OBJ checks for the spatial solver.
const T = require('three')
const fs = require('node:fs')
const assert = require('node:assert/strict')
const {spawnSync} = require('node:child_process')
const {join} = require('node:path')
const tmp = fs.mkdtempSync(join(require('node:os').tmpdir(),'bob-ik6-'))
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
const vec=a=>new T.Vector3(...a)
const rad=T.MathUtils.degToRad
const rot=a=>new T.Euler(...a.map(rad),'ZYX')
const pair=([a,b])=>'('+tuple(a)+','+tuple(b)+')'
const axes=[[1,0,0],[0,1,0],[0,0,1]]
const rows={train:[],eval:[]}
let orientationError=0
function reference([a,w],l,m,offset){
    const root=new T.Bone(),lower=new T.Bone(),wrist=new T.Bone(),tool=new T.Bone()
    root.rotation.copy(rot([0,-a[1],a[0]]))
    lower.position.x=l
    lower.rotation.y=-rad(a[2])
    wrist.position.x=m
    wrist.rotation.copy(rot(w))
    tool.position.copy(vec(offset))
    root.add(lower)
    lower.add(wrist)
    wrist.add(tool)
    root.updateMatrixWorld(true)
    return [tool.getWorldPosition(new T.Vector3()),tool.getWorldQuaternion(new T.Quaternion())]
}
function checkPose(q,goal,l,m,offset){
    const [p,r]=reference(q,l,m,offset)
    const err=p.distanceTo(vec(goal[0]))
    const desired=new T.Quaternion().setFromEuler(rot(goal[1]))
    const d=Math.max(...axes.map(v=>vec(v).applyQuaternion(r).distanceTo(vec(v).applyQuaternion(desired))))
    assert(err<1e-7 && d<1e-7,JSON.stringify({q,goal,err,d}))
    maxError=Math.max(maxError,err)
    orientationError=Math.max(orientationError,d)
}
function center(pts){
    assert.equal(pts.length,8)
    return pts.reduce((s,v)=>s.add(v),new T.Vector3()).divideScalar(8).toArray()
}
function record(held,prompt,code){
    rows[held?'eval':'train'].push(JSON.stringify({messages:[{role:'user',content:prompt},{role:'assistant',content:code}]}))
}
function sample(pos,orientation,held){
    const offset=held?[0.55,-0.23,0.31]:[0.4,0,0],l=held?3.5:4,m=3
    const goal=[pos,orientation]
    const code=[
        's = ik6('+pair(goal)+','+l+','+m+',tool='+tuple(offset)+')',
        'q = s[0]',
        'tip = node(box(0.6,0.3,0.1,at='+tuple(offset)+'),position=('+m+',0,0),rotation=s[1])',
        'lower = node(tip,position=('+l+',0,0),rotation=(0,-q[2],0))',
        'part = bake(node(lower,rotation=(0,-q[1],q[0])))'
    ].join('\n')
    const pts=run(code)
    assert.equal(pts.length,8)
    for(const x of [-.3,.3]) for(const y of [-.15,.15]) for(const z of [-.05,.05]){
        const v=vec([x,y,z]).applyEuler(rot(orientation)).add(vec(pos))
        const i=pts.findIndex(p=>p.distanceTo(v)<1e-7)
        assert(i>=0,code)
        maxError=Math.max(maxError,pts.splice(i,1)[0].distanceTo(v))
        vertices++
    }
    // Probe all six angles separately. A symmetric box alone cannot detect a half turn.
    const probes=run(code.split('\n')[0]+'\npart=group(box(1,1,1,at=s[0]),box(1,1,1,at=s[1]))')
    checkPose([center(probes.slice(0,8)),center(probes.slice(8))],goal,l,m,offset)
    record(held,'Bob code only. Use ik6 for links '+l+','+m+' and tool offset '+tuple(offset)+
        '. Bake only the 0.6 by 0.3 by 0.1 tool box as part, centered at world '+tuple(pos)+
        ' with XYZ degree angles '+tuple(orientation)+'.',code)
}
function trajectory(goals,prev,step,l,m,offset,split){
    const call='qs = ik6_path(['+goals.map(pair).join(',')+'],'+l+','+m+',tool='+tuple(offset)+
        ',previous='+pair(prev)+',max_step='+step+')'
    const probes=goals.flatMap((_,i)=>[0,1].map(k=>'box(1,1,1,at=qs['+i+']['+k+'])'))
    const pts=run(call+'\npart=group('+probes.join(',')+')')
    assert.equal(pts.length,16*goals.length)
    for(const g of goals){
        const q=[center(pts.splice(0,8)),center(pts.splice(0,8))]
        checkPose(q,g,l,m,offset)
        const delta=Math.max(...q.flat().map((v,i)=>Math.abs(v-prev.flat()[i])))
        assert(delta<=step+1e-7)
        maxDelta=Math.max(maxDelta,delta)
        prev=q
        samples++
    }
    if(split!==undefined) record(split,'Bob code only. Assign qs to the ik6_path for poses ['+
        goals.map(pair).join(',')+'], links '+l+','+m+', local tool offset '+tuple(offset)+
        ', seed '+call.split('previous=')[1].split(',max_step')[0]+', step cap '+step+' degrees.',call)
    return prev
}
try {
    for(const held of [false,true]){
        const positions=held?[[2,-3,2],[-2,1,3],[3,2,-1],[0,3,2]]:
            [[3,1,2],[2,-2,3],[-3,2,1],[-2,-2,2],[4,0,0],[0,0,4]]
        for(const p of positions) for(const x of (held?[17,137]:[-90,0,65]))
            for(const y of (held?[-89.9,-33,48,89.9]:[-90,-25,30,90]))
                for(const z of (held?[109,-168]:[-135,40])) sample(p,[x,y,z],held)
    }
    for(const held of [false,true]) for(const sign of [-1,1])
        for(const yaw of [-70,0,55]) for(const roll of [-50,45]){
            const seed=[[yaw,40,-80],[roll,sign*(held?84:30),12]]
            const tool=[.35,.1,-.2]
            const goals=Array.from({length:held?7:5},(_,i)=>{
                const [p,r]=reference([[yaw+i,40,-80],[roll,seed[1][1]+sign*i*2,12]],4,3,tool)
                const e=new T.Euler().setFromQuaternion(r,'ZYX')
                return [p.toArray(),[e.x,e.y,e.z].map(T.MathUtils.radToDeg)].map(a=>a.map(v=>+v.toFixed(12)))
            })
            trajectory(goals,seed,5,4,3,tool,held)
        }
    for(const s of [-1,1]){
        const poses=[88,89,90,91,92].map(y=>[[7,0,0],[22,s*y,-13]])
        trajectory(poses,[[0,0,0],[22,s*87,-13]],2,4,3,[0,0,0])
    }
    const last=trajectory([179,180,-179,-178].map(x=>[[7,0,0],[x,0,0]]),
        [[0,0,0],[178,0,0]],2,4,3,[0,0,0])
    assert(Math.abs(last[1][0]-182)<1e-7)
    const bad=[
        ['ik6(((8,0,0),(0,0,0)),4,3)',/unreachable/],
        ['ik6(((7,0,0),(0,0,180)),4,3,tool=(1,0,0))',/unreachable/],
        ['ik6((1,2,3),4,3)',/two triples/],
        ['ik6(((7,0,0),(0,0,0)),4,3,tool=(1,2))',/triple/],
        ['ik6_path([],4,3)',/nonempty/],
        ['ik6_path([((7,0,0),(0,0,0)),((7,0,0),(90,0,0))],4,3,max_step=5)',/sample 1/],
        ['ik6(((7,0,0),(0,0,0)),4,3,elbow=(30,45))',/limits/]]
    for(const [call,err] of bad) run('q='+call,err)
    fs.mkdirSync('.dust-out',{recursive:true})
    for(const [split,list] of Object.entries(rows)){
        assert.equal(new Set(list).size,list.length)
        fs.writeFileSync('.dust-out/wrist-'+split+'.jsonl',list.join('\n')+'\n')
        console.log(split,list.length)
    }
    console.log({vertices,samples,maxError,orientationError,maxDelta,rejected:bad.length})
} finally {fs.rmSync(tmp,{recursive:true,force:true})}
