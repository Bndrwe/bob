use crate::text::Fail;
use super::{expose, picture, prepare_frame, render_frames, render_image, write_frame, Interp, Opts, Scene};
use crate::math::Real;
use std::mem;
use std::sync::mpsc::sync_channel;
use std::thread;

pub(super) fn run(
    it: &mut Interp,
    src: &str,
    o: &Opts,
    n: usize,
    fps: usize,
    cold: Real,
    written: &mut Vec<String>,
) -> Result<String, Fail> {
    if !o.metal || o.fast {
        return render_frames(it, src, o, n, fps, cold, written);
    }
    let mut sum = (Vec::new(), None);
    let mut resume = 0;
    let mut stats = String::new();
    if n > 1 && it.scene.render.shutter.0 <= 0.0 {
        resume = n;
        // The interpreter holds Rc values, so it stays on this thread. Two rendezvous channels
        // hand over only the current scene and the finished image.
        let mut last = Scene::new();
        stats = thread::scope(|scope| -> Result<_, Fail> {
            let written = &mut *written;
            let (send_scene, scenes) = sync_channel(0);
            let (send_image, images) = sync_channel(0);
            let mut held = it.held;
            let last = &mut last;
            let renderer = scope.spawn(move || -> Result<_, Fail> {
                for scene in scenes {
                    *last = scene?;
                    let image = render_image(last, o, &mut (Vec::new(), None), 0, true, &mut held)?;
                    if send_image.send(image).is_err() {
                        break;
                    }
                }
                Ok(held)
            });
            let writer = scope.spawn(move || -> Result<String, Fail> {
                let mut stats = String::new();
                for (k, image) in images.into_iter().enumerate() {
                    stats = write_frame(image, o, k, n, fps, written)?;
                }
                Ok(stats)
            });
            for k in 0..n {
                let ready = prepare_frame(it, src, o, crate::math::rl(k as f64), n, fps, true);
                // A script can enable motion blur mid-clip. Drain earlier frames before sampling it.
                let r = &it.scene.render;
                if ready.is_ok() && !r.fast && r.shutter.0 > 0.0 && r.spp >= 4 {
                    resume = k;
                    break;
                }
                let scene = ready.map(|_| mem::replace(&mut it.scene, Scene::new()));
                let failed = scene.is_err();
                if send_scene.send(scene).is_err() || failed {
                    break;
                }
            }
            drop(send_scene);
            // Report a write error from an earlier frame before evaluation or render errors
            // from later ones.
            let stats = writer.join().expect("frame writer panicked")?;
            it.held = renderer.join().expect("frame renderer panicked")?;
            Ok(stats)
        })?;
        if resume == n {
            it.scene = last;
            return Ok(stats);
        }
        drop(last);
        let image = expose(it, src, o, resume, n, fps, &mut sum, std::time::Instant::now())?;
        stats = write_frame(image, o, resume, n, fps, written)?;
        resume += 1;
    }
    for k in resume..n {
        stats = write_frame(picture(it, src, o, k, n, fps, &mut sum)?, o, k, n, fps, written)?;
    }
    Ok(stats)
}
