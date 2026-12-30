            // Uniformly select a light from each stratum of consecutive lights.
            // Refresh the independent offset every block of samples. The index
            // uses the global sample number, never the HIP tile or dispatch.
            const u32 width = 4u;
            const u32 lights = cfg.counts.y;
            const float indirect = bounce >= 1 ? cfg.params.y : 0.0f;
            const u32 salt = hash32(rng.key ^ hash32(vertex++ + 0xb5297a4du));
            for (u32 j = 0; j < nSamples; ) {
                // Environment, emissive meshes and a short tail are sampled
                // individually. The hit-light MIS density stays per source.
                const u32 span = j + width <= lights ? width : 1u;
                const u32 block = rng.idx & ~(span-1u);
                const u32 offset = hash32(salt ^ hash32(j) ^ hash32(block + 0x68e31da4u));
                const u32 k = j + ((rng.idx ^ offset) & (span-1u));
                F3 dl = direct_sample(sc, m, s.p, po, n, s.ng, wo, probs, rng, k);
                // Reweight the same clamped quantity the full estimator sums.
                L += limit_energy(beta * dl, indirect) * float(span);
                j += span;
            }
