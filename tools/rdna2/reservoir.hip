            // Evaluate all four unoccluded candidates. Reservoir selection only
            // subsamples the visibility tests, so both MIS densities are unchanged.
            const u32 width = 4u;
            const u32 salt = hash32(rng.key ^ hash32(vertex++ + 0xb5297a4du) ^ hash32(rng.idx));
            const float indirect = bounce >= 1 ? cfg.params.y : 0.0f;
            for (u32 first = 0; first < nSamples;  ) {
                // Keep image-based lighting, mesh emitters and any short tail separate.
                const u32 span = first+width<=cfg.counts.y ? width : 1u;
                float total=0.0f, score=0.0f, tmax=0.0f;
                F3 chosen(0.0f), direction(0.0f);
                for (u32 j=first; j<first+span; ++j) {
                    LightSample ls = candidate(sc,s.p,rng,j);
                    if (ls.dist<=0.0f || dot(ls.wi,s.ng)<=0.0f) continue;
                    F3 f = eval_opaque(m,n,wo,ls.wi);
                    float mis = ls.pdf>0.0f ? power_heuristic(ls.pdf,pdf_opaque(m,n,wo,ls.wi,probs)) : 1.0f;
                    F3 contrib = beta * (f * ls.radiance * mis);
                    float w = max3(contrib);
                    if (indirect>0.0f) w = fminf(indirect,w);
                    if (!(w>0.0f)) continue;
                    total += w;
                    float u = fminf(float(hash32(salt ^ hash32(j))) * 0x1p-32f, 0x1.fffffep-1f);
                    if (u * total < w || score==0.0f) {
                        score=w;
                        tmax=ls.dist;
                        chosen=contrib;
                        direction=ls.wi;
                    }
                }
                first += span;
                if (score>0.0f) {
                    // The full renderer clamps each visible term independently.
                    // Divide by selection probability only AFTER that operation.
                    F3 tr=visibility(sc,po,direction,tmax);
                    L += limit_energy(chosen * tr,indirect) * (total/score);
                }
            }
