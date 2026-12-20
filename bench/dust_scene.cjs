// Install three@0.180.0 outside the repository and set NODE_PATH.
const T = require('three')
const fs = require('node:fs')
const assert = require('node:assert/strict')
const {spawnSync} = require('node:child_process')
const {tmpdir} = require('node:os')
const {join} = require('node:path')
assert.equal(T.REVISION, '180')
const tmp = fs.mkdtempSync(join(tmpdir(), 'bob-sg-'))
const obj = join(tmp, 'rig.obj')
const tuple = a => '(' + a.join(',') + ')'
const zero = [0,0,0], one = [1,1,1]
let vertices = 0, maxError = 0, orderChecks = 0

function evaluate(input, valid=true) {
    const args = ['eval','--json',...(valid ? ['--out',obj] : []),'-']
    const p = spawnSync(process.argv[2], args, {input:input+'\n',encoding:'utf8',timeout:5000})
    assert.ifError(p.error)
    const r = JSON.parse(p.stdout)
    assert.equal(r.ok,valid,input+' '+r.error)
    if (valid) assert.equal(p.status,0)
    return r
}

// Three.js reference uses nested Object3D frames for the two pivot offsets.
function frame(children, position, rotation=zero, scale=one, pivot=zero) {
    const top = new T.Group(), inner = new T.Group()
    top.position.fromArray(position).add(new T.Vector3(...pivot))
    top.rotation.set(...rotation.map(T.MathUtils.degToRad),'ZYX')
    top.scale.fromArray(scale)
    inner.position.fromArray(pivot).negate()
    top.add(inner)
    inner.add(...children)
    return top
}

function verify(scene, code) {
    scene.updateMatrixWorld(true)
    const expected = []
    const reversed = []
    scene.traverse(n => {
        if (!n.isMesh) return
        const wrong = new T.Matrix4()
        for (let p=n;p;p=p.parent) wrong.multiply(p.matrix)
        reversed.push(new T.Vector3().applyMatrix4(wrong))
        const {width:w,height:h,depth:d} = n.geometry.parameters
        for (const x of [-w/2,w/2]) for (const y of [-h/2,h/2]) for (const z of [-d/2,d/2])
            expected.push(new T.Vector3(x,y,z).applyMatrix4(n.matrixWorld))
    })
    const r = evaluate(code)
    assert.deepEqual(Object.keys(r.parts),['rig'])
    assert.equal(r.parts.rig.watertight,true)
    assert.equal(r.parts.rig.components ?? 1,expected.length/8)
    const actual = fs.readFileSync(obj,'utf8').split('\n').filter(s=>s.startsWith('v '))
        .map(s=>new T.Vector3(...s.trim().split(/\s+/).slice(1).map(Number)))
    fs.unlinkSync(obj)
    assert.equal(actual.length,expected.length)
    // Affine transforms preserve the centroid. Reverse composition must fail
    // even if vertices were reordered during OBJ export.
    const center = actual.reduce((acc,v)=>acc.add(v),new T.Vector3()).divideScalar(actual.length)
    const bad = reversed.reduce((acc,v)=>acc.add(v),new T.Vector3()).divideScalar(reversed.length)
    assert(center.distanceTo(bad)>1e-7,code)
    orderChecks++
    for (const v of actual) {
        const i = expected.findIndex(e=>v.distanceTo(e)<1e-7)
        assert(i>=0,code+' vertex '+v.toArray())
        maxError = Math.max(maxError,v.distanceTo(expected.splice(i,1)[0]))
        vertices++
    }
}

function sample(i, angle, held) {
    const dims = [1+i%3,2,0.5+i/8], offset = [2+i/4,1,-1]
    const spin = [angle,0,held?23:0], rootSpin = [0,angle/2,-angle]
    const size = [1+i/10,0.75,1.25], pivot = [1,-1,i%2], pos = [i-3,2,1]
    const mesh = new T.Mesh(new T.BoxGeometry(...dims))
    const arm = frame([mesh],offset,spin)
    const lines = ['arm = node(box'+tuple(dims)+',position='+tuple(offset)+',rotation='+tuple(spin)+')']
    const children = [arm]
    let names = 'arm'
    let extra = ''
    if (held) {
        const shift = [-12,3,1]
        children.push(frame([arm.clone()],shift,[0,90,0]))
        lines.push('copy = node(arm,position='+tuple(shift)+',rotation=(0,90,0))')
        names += ',copy'
        extra = ' Also reuse arm under a second frame rotated 90 degrees about Y and translated by (-12,3,1).'
    } else if (i%2) {
        children.push(frame([new T.Mesh(new T.BoxGeometry(1,1,1))],[-6,0,0]))
        names += ',node(box(1,1,1),position=(-6,0,0))'
        extra = ' Include a sibling unit cube centered at (-6,0,0).'
    }
    const scene = frame(children,pos,rootSpin,size,pivot)
    lines.push('rig = bake(node('+names+',position='+tuple(pos)+',rotation='+tuple(rootSpin)+
               ',scale='+tuple(size)+',pivot='+tuple(pivot)+'))')
    const code = lines.join('\n')
    verify(scene,code)
    const prompt = 'Bob scene graph code only. Make arm from a centered box of size '+tuple(dims)+
        ' with local XYZ angles '+tuple(spin)+' degrees and position '+tuple(offset)+'.'+extra+
        ' Parent the result under one node with scale '+tuple(size)+', XYZ angles '+tuple(rootSpin)+
        ' degrees, local pivot '+tuple(pivot)+' and position '+tuple(pos)+'. Bake as rig.'
    return JSON.stringify({messages:[{role:'user',content:prompt},{role:'assistant',content:code}]})
}

try {
    const invalid = ['node()','node(1)','node(box(1,1,1),scale=(1,0,1))',
        'node(box(1,1,1),position=(1,2))','bake(box(1,1,1))','bake()',
        'bake(node(box(1,1,1)),1)','node(box(1,1,1),unknown=2)']
    for (const s of invalid) evaluate('rig = '+s,false)
    evaluate('a=node(box(1,1,1))\n'+'a=node(a)\n'.repeat(64)+'rig=bake(a)',false)
    evaluate('a=node(box(1,1,1))\n'+'a=node(a,a)\n'.repeat(17)+'rig=bake(a)',false)
    const rows = {train:[],eval:[]}
    for (const angle of [0,15,-30,45,60,-90,120,180])
        for(let i=0;i<12;i++) rows.train.push(sample(i,angle,false))
    for (const angle of [17,-43,121,-155])
        for(let i=0;i<9;i++) rows.eval.push(sample(i,angle,true))
    fs.mkdirSync('.dust-out',{recursive:true})
    for (const [split, examples] of Object.entries(rows)) {
        assert.equal(new Set(examples).size,examples.length)
        fs.writeFileSync('.dust-out/scene-'+split+'.jsonl',examples.join('\n')+'\n')
        console.log(split,examples.length)
    }
    console.log({vertices,maxError,orderChecks,invalid:invalid.length+2})
} finally {
    fs.rmSync(tmp,{recursive:true,force:true})
}
