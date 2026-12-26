//! Windows HIP 6 runtime for the embedded gfx1030 code object.
//! Inputs are Bob's packed scene data, outputs are fully resolved RGBA bytes.
use super::{Blob, F4};
use std::ffi::{c_char, c_void, CStr};
use std::ptr::{null_mut, from_ref};
use std::sync::OnceLock;
use std::time::Instant;

type Ptr = *mut c_void;
type Status = i32;
type Result<T> = std::result::Result<T, String>;
const CODE: &[u8] = include_bytes!("gfx1030.co");
const SYSTEM32: u32 = 0x800;

#[link(name="kernel32")]
extern "system" {
    fn LoadLibraryExW(path: *const u16, reserved: Ptr, flags: u32) -> Ptr;
    fn GetProcAddress(module: Ptr, name: *const u8) -> Ptr;
}

// Load only the system driver, lazily. A CPU-only command never loads HIP.
macro_rules! hip_api {
    ($($field:ident: $name:ident($($t:ty),*) -> $ret:ty;)+) => {
        struct Api { $($field: unsafe extern "C" fn($($t),*) -> $ret,)+ }
        impl Api {
            unsafe fn load() -> Result<Self> {
                let name: Vec<u16> = "amdhip64_6.dll\0".encode_utf16().collect();
                let dll = LoadLibraryExW(name.as_ptr(), null_mut(), SYSTEM32);
                if dll.is_null() {
                    return Err(format!("Loading Windows HIP 6: {}", std::io::Error::last_os_error()));
                }
                // The DLL is held for the lifetime of the process. Signatures follow HIP 6.4.
                Ok(Self { $($field: {
                    let p = GetProcAddress(dll,concat!(stringify!($name),"\0").as_ptr());
                    if p.is_null() { return Err(format!("Missing HIP 6 entry point {}",stringify!($name))); }
                    std::mem::transmute::<Ptr,unsafe extern "C" fn($($t),*) -> $ret>(p)
                },)+ })
            }
        }
    };
}

hip_api! {
    init: hipInit(u32) -> Status;
    runtime: hipRuntimeGetVersion(*mut i32) -> Status;
    count: hipGetDeviceCount(*mut i32) -> Status;
    props: hipGetDevicePropertiesR0600(Ptr,i32) -> Status;
    select: hipSetDevice(i32) -> Status;
    error: hipGetErrorString(Status) -> *const c_char;
    module_load: hipModuleLoadData(*mut Ptr,*const u8) -> Status;
    module_free: hipModuleUnload(Ptr) -> Status;
    kernel: hipModuleGetFunction(*mut Ptr,Ptr,*const c_char) -> Status;
    alloc: hipMalloc(*mut Ptr,usize) -> Status;
    free: hipFree(Ptr) -> Status;
    copy: hipMemcpy(Ptr,*const c_void,usize,i32) -> Status;
    launch: hipModuleLaunchKernel(Ptr,u32,u32,u32,u32,u32,u32,u32,Ptr,*mut Ptr,*mut Ptr) -> Status;
    sync: hipDeviceSynchronize() -> Status;
}

impl Api {
    fn check(&self, status: Status, what: &str) -> Result<()> {
        if status == 0 { return Ok(()); }
        let p = unsafe { (self.error)(status) };
        let message = if p.is_null() { "unknown".into() } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy()
        };
        Err(format!("{what}: {message} (HIP {status})"))
    }
}

fn driver() -> Result<(&'static Api,String)> {
    static LIB: OnceLock<Result<Api>> = OnceLock::new();
    let api = LIB.get_or_init(|| unsafe { Api::load() }).as_ref().map_err(Clone::clone)?;
    let mut count = 0;
    let mut version = 0;
    unsafe {
        api.check((api.init)(0),"hipInit")?;
        api.check((api.runtime)(&mut version),"hipRuntimeGetVersion")?;
        api.check((api.count)(&mut count),"hipGetDeviceCount")?;
    }
    if version / 10_000_000 != 6 { return Err(format!("Unsupported HIP ABI {version}")); }
    let mut available = Vec::new();
    for index in 0..count {
        // HIP R0600 on Win64: name[256] at byte 0, gcnArchName[256] at 1160.
        // Use aligned, oversized storage. Fail closed on an unrecognised layout.
        let mut prop = [0u64;1024];
        let bytes = unsafe {
            api.check((api.props)(prop.as_mut_ptr().cast(),index),"hipGetDevicePropertiesR0600")?;
            std::slice::from_raw_parts(prop.as_ptr().cast::<u8>(),std::mem::size_of_val(&prop))
        };
        let name = super::text(&bytes[..256]);
        let isa = super::text(&bytes[1160..1416]);
        if isa.split(':').next() == Some("gfx1030") {
            unsafe { api.check((api.select)(index),"hipSetDevice")?; }
            return Ok((api,format!("{name} ({isa}, HIP {version})")));
        }
        available.push(format!("{name} {isa}"));
    }
    Err(format!("Expected AMD gfx1030, found {:?}",available))
}

pub(super) fn device() -> Result<String> {
    driver().map(|(_,name)|name)
}

// HIP creates its primary context on first allocation. Overlap that one-time
// cost with CPU scene construction, without sharing any device pointers.
pub(super) fn prepare() -> Result<()> {
    let (api,_) = driver()?;
    let mut ptr = null_mut();
    unsafe {
        api.check((api.alloc)(&mut ptr,16),"Initializing HIP allocation")?;
        api.check((api.free)(ptr),"Releasing initialization buffer")
    }
}

struct Frame {
    api: &'static Api,
    module: Ptr,
    buffers: Vec<Ptr>,
}

impl Drop for Frame {
    fn drop(&mut self) {
        unsafe {
            for p in self.buffers.drain(..) { (self.api.free)(p); }
            (self.api.module_free)(self.module);
        }
    }
}

impl Frame {
    fn load(api: &'static Api) -> Result<Self> {
        let mut module = null_mut();
        unsafe { api.check((api.module_load)(&mut module,CODE.as_ptr()),"Loading gfx1030 module")?; }
        Ok(Self { api, module, buffers: Vec::with_capacity(16) })
    }

    fn buffer(&mut self, length: usize) -> Result<Ptr> {
        let mut p = null_mut();
        unsafe { self.api.check((self.api.alloc)(&mut p,length.max(16)),"hipMalloc")?; }
        self.buffers.push(p);
        Ok(p)
    }

    fn function(&self, name: &str) -> Result<Ptr> {
        let c_name = std::ffi::CString::new(name).map_err(|_|"Invalid kernel name")?;
        let mut f = null_mut();
        unsafe { self.api.check((self.api.kernel)(&mut f,self.module,c_name.as_ptr()),name)?; }
        Ok(f)
    }

    // Parameter addresses remain valid until hipModuleLaunchKernel has copied the arguments.
    // Each dispatch completes before the next one, bounding work queued to the display GPU.
    unsafe fn run(&self, kernel: Ptr, w: u32, h: u32, args: &mut [Ptr]) -> Result<()> {
        self.enqueue(kernel,w,h,args,true)
    }
    unsafe fn enqueue(&self, kernel: Ptr, w: u32, h: u32, args: &mut [Ptr], sync: bool) -> Result<()> {
        self.api.check((self.api.launch)(kernel,w.div_ceil(8),h.div_ceil(8),1,8,8,1,
            0,null_mut(),args.as_mut_ptr(),null_mut()),"hipModuleLaunchKernel")?;
        if sync { self.api.check((self.api.sync)(),"hipDeviceSynchronize") } else { Ok(()) }
    }
}

fn arg<T>(p: &T) -> Ptr { from_ref(p).cast_mut().cast() }

pub(super) struct Stats {
    pub name: String,
    pub upload: f64,
    pub trace: f64,
    pub finish: f64,
    pub jobs: u64,
}

fn ms(t: Instant) -> f64 { t.elapsed().as_secs_f64() * 1000.0 }

// Safety: input blobs refer to live, initialized arrays packed by gpu::render.
// Their layouts match the static assertions in the COMGR compilation.
pub(super) unsafe fn execute(data: &[Blob;10], settings: F4, denoise: bool,
                            rgba: &mut [u8], frame: [u32;4]) -> Result<Stats> {
    let [w,h,spp,bounces] = frame;
    let count = w as usize * h as usize;
    if count == 0 || count > 1<<25 || spp == 0 || spp > 65536 || rgba.len() != count*4
        || w > 65535 || h > 65535 || bounces > 128 {
        return Err("Unsupported GPU resolution, sample count or bounce count".into());
    }
    let t0 = Instant::now();
    let (api,name) = driver()?;
    let mut dev = Frame::load(api)?;
    let mut buf = [null_mut();10];
    for (src,dst) in data.iter().zip(&mut buf) {
        *dst = dev.buffer(src.length)?;
        if src.length > 0 {
            api.check((api.copy)(*dst,src.bytes,src.length,1),"Uploading Bob scene")?;
        }
    }
    let cfg = buf[0];
    let paths = dev.buffer(count*48)?;
    let a = dev.buffer(count*16)?;
    let bloom = settings[2] > 0.0;
    let b = if denoise || bloom { dev.buffer(count*16)? } else { null_mut() };
    let c = if bloom { dev.buffer(count*16)? } else { null_mut() };
    let out = dev.buffer(count*4)?;
    let trace_kernel = dev.function("trace_pixels")?;
    let upload = ms(t0);
    let t1 = Instant::now();
    // Use short tiles instead of a monolithic frame. Preserve RNG and output buffers
    // across batches, including a final short batch or partial 8x8 workgroup.
    let budget = (524288u32 * 6 / bounces.max(6)).max(4096);
    let batch = (budget / count as u32).clamp(1,32);
    let tile_w = w.min(2048);
    let rows = (budget / batch / tile_w).max(1);
    let tile_h = if rows >= h { h } else if rows >= 8 { rows & !7 } else { rows };
    // The default stream preserves sample order. Bound outstanding work without
    // growing tiles or stalling the host after every launch.
    const GROUP: u64 = 8;
    let mut jobs = 0u64;
    for sample in (0..spp).step_by(batch as usize) {
        for y in (0..h).step_by(tile_h as usize) {
            for x in (0..w).step_by(tile_w as usize) {
                let job = [sample,batch.min(spp-sample),x,y];
                let tile = [tile_w.min(w-x),tile_h.min(h-y),0,0];
                let mut args = [null_mut();14];
                for (i,v) in buf.iter().enumerate() { args[i] = arg(v); }
                // The SAH layout has no index indirection. Use its former slot
                // for per-pixel coverage, reusing the final 4-byte RGBA buffer.
                args[10] = arg(&out);
                args[11] = arg(&paths);
                args[12] = arg(&job);
                args[13] = arg(&tile);
                dev.enqueue(trace_kernel,tile[0],tile[1],&mut args,(jobs+1)%GROUP==0)
                    .map_err(|e|format!("trace_pixels sample={sample} x={x} y={y}: {e}"))?;
                jobs += 1;
            }
        }
    }
    if jobs%GROUP != 0 {
        api.check((api.sync)(),"hipDeviceSynchronize after last trace tile")?;
    }
    let trace = ms(t1);
    let t2 = Instant::now();
    if denoise {
        dev.run(dev.function("denoise_prepare")?,w,h,&mut [arg(&cfg),arg(&paths),arg(&a)])?;
        let filter = dev.function("denoise_atrous")?;
        for step in [1u32,2,4,8] {
            let (src,dst) = if step == 1 || step == 4 { (a,b) } else { (b,a) };
            dev.run(filter,w,h,&mut [arg(&cfg),arg(&paths),arg(&src),arg(&dst),arg(&step)])?;
        }
    } else {
        dev.run(dev.function("resolve_color")?,w,h,&mut [arg(&cfg),arg(&settings),arg(&paths),arg(&a)])?;
    }
    if bloom {
        dev.run(dev.function("bloom_start")?,w,h,&mut [arg(&cfg),arg(&settings),arg(&a),arg(&b)])?;
        let blur = dev.function("bloom_pass")?;
        for pass in 0..12u32 {
            let (src,dst) = if pass%2 == 0 { (b,c) } else { (c,b) };
            dev.run(blur,w,h,&mut [arg(&cfg),arg(&settings),arg(&src),arg(&dst),arg(&a),arg(&pass)])?;
        }
    }
    dev.run(dev.function("finish_image")?,w,h,&mut [arg(&cfg),arg(&settings),arg(&a),arg(&out)])?;
    api.check((api.copy)(rgba.as_mut_ptr().cast(),out,rgba.len(),2),"Downloading HIP image")?;
    Ok(Stats {name,upload,trace,finish:ms(t2),jobs})
}
