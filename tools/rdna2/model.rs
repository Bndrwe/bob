// An optional per-primitive sagitta bound in local modeling units. Keep the
// original count as a lower bound. Round to complete quadrants so four axial
// extrema survive tessellation. Subsequent scaling also scales the error.
fn arc_steps(a:&Args, r:Real, count:usize, half:bool) -> Result<usize,String> {
    if !a.kw.iter().any(|(name,_)|name=="chord_error") { return Ok(count); }
    let error = match a.kw("chord_error") {
        Some(Value::Num(n)) => n.0,
        _ => return Err(st("chord_error requires a numeric tolerance")),
    };
    if !error.is_finite() || error <= 0.0 || !r.0.is_finite() || r.0 <= 0.0 {
        return Err(st("chord_error and circular radius must be positive and finite"));
    }
    // e=2r*sin(pi/(2n))^2. The sine form avoids cancellation for small e.
    let angle = (error / r.0 * 0.5).min(1.).sqrt().asin();
    let need = (std::f64::consts::FRAC_PI_2 / angle).ceil();
    if !need.is_finite() || need > 4096. {
        return Err(st("chord_error needs over 4096 segments, increase the tolerance"));
    }
    let full = (need as usize).max(4).next_multiple_of(4);
    Ok(count.max(if half {full/2} else {full}))
}

// Precompute only independent, literal subexpressions. Outer calls (including
// materials and transforms), symbol binding and possible errors stay ordered.
fn plan_solids(prog:&mut [Stmt], strict:bool) -> Vec<Option<Box<Mesh>>> {
    fn literal(e:&Expr, depth:usize)->bool {
        if depth>4 {return false;}
        match e {
            Expr::Num(n) => n.0.is_finite() && n.0.abs()<=4096.,
            Expr::Neg(x) => literal(x,depth+1),
            Expr::List(xs) => xs.len()<=1024 && xs.iter().all(|x|literal(x,depth+1)),
            _ => false,
        }
    }
    fn primitive_expr(e:&Expr)->bool {
        let Expr::Call(f,args,kwargs,_)=e else{return false};
        matches!(f.as_str(),"cyl"|"cylinder"|"pipe"|"extrude2d"|"box"|"gear")
            && args.iter().all(|x|literal(x,0))
            && kwargs.iter().all(|(name,x)|name!="at" && name!="chord_error" && literal(x,0))
    }
    fn independent(e:&Expr)->bool {
        let Expr::Call(name,args,kwargs,_)=e else{return false};
        match name.as_str() {
            "gear" => primitive_expr(e),
            "bevel" if args.len()==3 => primitive_expr(&args[0])
                && matches!(&args[1],Expr::Name(n) if n=="rim" || n=="all")
                && literal(&args[2],0)
                && kwargs.iter().all(|(key,v)|key=="segs" && matches!(v,Expr::Num(n) if n.0<=12.)),
            _ => false
        }
    }
    // Never speculate across user functions or bindings that could change
    // selector resolution. Only follow a top-level pipe's first argument.
    if prog.len()<24 || prog.iter().any(|s|match s {
        Stmt::Def(..)=>true,
        Stmt::Assign(n,..)=>n=="all" || n=="rim",
        _=>false,
    }) {return Vec::new();}
    let mut jobs=Vec::new();
    for stmt in prog {
        let Stmt::Assign(_,mut_expr,line)=stmt else{continue};
        let mut expr=mut_expr;
        for _ in 0..24 {
            if independent(expr) {
                jobs.push((expr,*line));
                break;
            }
            match expr {
                Expr::Call(f,args,_,_) if !args.is_empty() &&
                    matches!(f.as_str(),"move"|"rot"|"scale"|"mat"|"cut"|"translate"|"rotate")
                    =>expr=&mut args[0],
                _=>break,
            }
        }
    }
    let workers=std::thread::available_parallelism().map_or(1,usize::from).min(8);
    if jobs.len()<8 || jobs.len()>4096 || workers<2 {return Vec::new();}
    let mut ready:Vec<Option<Box<Mesh>>>=(0..jobs.len()).map(|_|None).collect();
    let queue=std::sync::Mutex::new(jobs.into_iter().zip(ready.iter_mut()).enumerate());
    std::thread::scope(|scope|{
        for _ in 0..workers {
            scope.spawn(||loop{
                let Some((id,((expr,line),slot)))=queue.lock().unwrap().next() else{break};
                let mut sub=Interp::new();
                sub.strict=strict;
                sub.line=line;
                if let Ok(Value::Mesh(mesh))=sub.eval(expr) {
                    if sub.scene.warn.is_empty() && sub.loose.is_none() && sub.missing_assets.is_empty() {
                        *slot=Some(mesh);
                        *expr=Expr::Ready(id);
                    }
                }
            });
        }
    });
    ready
}
