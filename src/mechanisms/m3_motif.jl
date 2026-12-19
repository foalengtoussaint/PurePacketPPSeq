# mechanisms/m3_motif.jl - Level m=3 Motif Archetype Dictionary, Loadings & Amplitude Dynamics
#
# Generative Role:
# - Governs the sequence motif archetype dictionary M = {m_1, ..., m_M}:
#   1. Nonparametric Data-Driven Motif Birth: proposes brand-new sequence motifs M -> M+1
#      from unassigned background spike bursts that exceed the Occam complexity threshold.
#   2. Occam Motif Death: prunes non-frozen motifs whose active occurrence count drops to 0 (M -> M-1).
#   3. Frozen Motif Preservation: protects baseline task motifs (e.g., motifs 1..9) from deletion.
# - Enforces exact translational gauge symmetry on manifold loadings W:
#     sum_{p=1}^{P_m} kappa_{m,p} W_{r,p} == 0
#   where kappa_{m,p} = 1.0 / var_p is the precision of emission packet p.
# - Coordinates occurrence-level amplitude / motor vigor dynamics c_e ~ Gamma(alpha_c, beta_c)
#   modulating the motif's overall emission intensity across continuous time.

"""
    project_translational_gauge!(m::PurePacketMotif, active_mask::BitVector)

Strictly projects manifold deformation loadings W onto the orthogonal subspace:
    sum_p kappa_{m,p} W_{r,p} == 0
for all active ARD dimensions r.
Zeroes out dormant dimensions.
"""
function project_translational_gauge!(m::PurePacketMotif, active_mask::BitVector)
    P = length(m.packets)
    P == 0 && return
    R_max = length(active_mask)
    tot_prec = sum(1.0 / m.packets[p].var for p in 1:P)
    tot_prec <= 0.0 && return

    for r in 1:R_max
        if active_mask[r]
            w_mean = sum((1.0 / m.packets[p].var) * m.W[r, p] for p in 1:P) / tot_prec
            @views m.W[r, :] .-= w_mean
        else
            @views m.W[r, :] .= 0.0
        end
    end
end

"""
    compute_gauge_error(m::PurePacketMotif, active_mask::BitVector) -> Float64

Evaluates maximum normalized gauge error across active ARD axes:
    max_r |sum_p kappa_p W_{r,p}| / sum_p kappa_p
Verifies exact machine-zero gauge invariance.
"""
function compute_gauge_error(m::PurePacketMotif, active_mask::BitVector)::Float64
    P = length(m.packets)
    P == 0 && return 0.0
    tot_prec = sum(1.0 / pkt.var for pkt in m.packets)
    tot_prec <= 0.0 && return 0.0

    max_err = 0.0
    for r in 1:length(active_mask)
        if active_mask[r]
            err = abs(sum((1.0 / m.packets[p].var) * m.W[r, p] for p in 1:P) / tot_prec)
            max_err = max(max_err, err)
        end
    end
    return max_err
end

"""
    detect_and_birth_new_motifs!(
        motifs::Dict{Int, PurePacketMotif},
        occurrences::Dict{Int, PureOccurrence},
        assign::Vector{SpikeAssignment},
        spike_t::Vector{Float64},
        spike_neuron::Vector{Int},
        bg_rates::Vector{Float64},
        T_total::Float64,
        R_current::Int;
        N_channels::Int=411,
        W_window::Float64=0.40,
        min_channels::Int=5,
        min_spikes::Int=8,
        K_candidates::Int=30,
        occam_motif::Float64=20.0,
        rng::AbstractRNG=Random.default_rng()
    ) -> Int

Proposes brand-new sequence motifs M -> M+1 from dense unassigned background spike bursts.
Evaluates the Marginal Log-Evidence Delta ln M of a candidate new motif against the Poisson
background null hypothesis:
    Delta ln M = sum_{p=1}^P ln( (a_p * N(0; 0, sigma_p^2)) / lambda_{0, c(p)} )
Accepts the birth if Delta ln M > occam_motif, initializing a new PurePacketMotif, its packets,
and its seed occurrence.
"""
function detect_and_birth_new_motifs!(
    motifs::Dict{Int, PurePacketMotif},
    occurrences::Dict{Int, PureOccurrence},
    assign::Vector{SpikeAssignment},
    spike_t::Vector{Float64},
    spike_neuron::Vector{Int},
    bg_rates::Vector{Float64},
    T_total::Float64,
    R_current::Int;
    N_channels::Int=411,
    W_reach::Float64=0.75,
    min_packets::Int=1,
    min_spikes::Int=2,
    K_candidates::Int=30,
    occam_motif::Union{Float64, Nothing}=nothing,
    gamma_motif::Float64=100.0,
    alpha_a::Float64=1.0,
    beta_a::Float64=1.0,
    alpha_c::Float64=10.0,
    beta_c::Float64=10.0,
    alpha_m::Float64=0.05,
    beta_m::Float64=1.0,
    counts_bg::Union{Vector{Int}, Nothing}=nothing,
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    W_window::Union{Nothing, Float64}=nothing,
    min_channels::Union{Nothing, Int}=nothing,
    seed_cache::Union{Nothing, Dict{Tuple{Int, Int}, Tuple{Float64, Float64}}}=nothing,
    birthed_seed_info::Union{Nothing, Dict{Int, Tuple{Int, Int, Float64, Int}}}=nothing
)::Int
    N_spikes = length(spike_t)
    N_spikes < min_spikes && return 0

    reach = W_window !== nothing ? W_window : W_reach
    req_chans = min_channels !== nothing ? min_channels : 1
    req_pkts = max(min_packets, 1)

    tau_ref = 0.003
    chan_pen = log(Float64(max(1, N_channels)))

    # Precompute live explained rate lam_all[idx] = lam_bg + sum_{existing occs} lam_occ on ALL spikes
    lam_all = Vector{Float64}(undef, N_spikes)
    chan_counts = zeros(Int, N_channels)
    min_prior = 1.0 / (1.0 + T_total)
    base_bg_tot = sum(1 <= c <= length(bg_rates) ? max(bg_rates[c], min_prior) : 0.5 for c in 1:N_channels; init=0.0)
    pooled_lam = Vector{Float64}(undef, N_spikes)
    if N_spikes > 200
        w_spk = 200
        half_w = 100
        @inbounds for idx in 1:N_spikes
            lo = max(1, idx - half_w)
            hi = min(N_spikes, lo + w_spk)
            if hi == N_spikes
                lo = max(1, hi - w_spk)
            end
            dt_span = max(spike_t[hi] - spike_t[lo], 1e-6)
            pooled_lam[idx] = max(Float64(hi - lo) / dt_span, 1e-12)
        end
    else
        fill!(pooled_lam, base_bg_tot)
    end
    @inbounds for idx in 1:N_spikes
        c = spike_neuron[idx]
        t_s = spike_t[idx]
        if 1 <= c <= N_channels
            chan_counts[c] += 1
        end
        lam_all[idx] = if ou_ctx !== nothing
            max(exp(evaluate_background_log_intensity(ou_ctx, bg_rates, c, t_s)), 1e-12)
        else
            (1 <= c <= length(bg_rates)) ? max(bg_rates[c], min_prior) : 0.5
        end
    end

    for occ in values(occurrences)
        haskey(motifs, occ.motif) || continue
        m_ex = motifs[occ.motif]
        for pkt in m_ex.packets
            sig = sqrt(pkt.var)
            pred_s = 0.0
            @inbounds for r in 1:min(size(m_ex.W, 1), length(occ.u))
                pred_s += m_ex.W[r, pkt.id] * occ.u[r]
            end
            t_pred = occ.tau + pkt.mu + pred_s
            i_lo = searchsortedfirst(spike_t, t_pred - 4.0 * sig)
            i_hi = searchsortedlast(spike_t, t_pred + 4.0 * sig)
            coef = occ.amplitude * pkt.mass / (sqrt(2π) * sig)
            @inbounds for idx in i_lo:i_hi
                dt = spike_t[idx] - t_pred
                rate_val = coef * exp(-0.5 * (dt * dt) / pkt.var)
                pooled_lam[idx] += rate_val
                if spike_neuron[idx] == pkt.channel
                    lam_all[idx] += rate_val
                end
            end
        end
    end

    # Collect ALL spikes per channel for assignment-independent CUSUM seeding
    chan_t = [Float64[] for _ in 1:N_channels]
    chan_lam = [Float64[] for _ in 1:N_channels]
    @inbounds for idx in 1:N_spikes
        c = spike_neuron[idx]
        if 1 <= c <= N_channels
            push!(chan_t[c], spike_t[idx])
            push!(chan_lam[c], lam_all[idx])
        end
    end

    seeds = @NamedTuple{t0::Float64, t_start::Float64, t_end::Float64, net::Float64, chan::Int}[]
    for c in 1:N_channels
        length(chan_t[c]) < 2 && continue
        for ex in cusum_scan_excursions(chan_t[c], chan_lam[c], tau_ref; extra_tax=chan_pen)
            push!(seeds, (t0=ex.t0, t_start=ex.t_start, t_end=ex.t_end, net=ex.net, chan=c))
        end
    end
    for ex in cusum_scan_excursions(spike_t, pooled_lam, tau_ref; propose_only=true)
        push!(seeds, (t0=ex.t0, t_start=ex.t_start, t_end=ex.t_end, net=ex.net, chan=0))
    end
    isempty(seeds) && return 0
    sort!(seeds, by=s -> s.net, rev=true)

    n_motifs_birthed = 0

    for sd in seeds
        t_seed = sd.t0
        t_start = W_window !== nothing ? max(0.0, t_seed - W_window) : max(0.0, sd.t_start - 1e-6)
        t_end = W_window !== nothing ? min(t_seed + W_window, T_total) : min(sd.t_end + 1e-6, T_total)
        (t_end - t_start) < 2.0 * tau_ref && continue

        i_start = searchsortedfirst(spike_t, t_start)
        i_stop = searchsortedlast(spike_t, t_end)
        i_start > i_stop && continue

        nw_win = i_stop - i_start + 1
        sum_log_lam = 0.0
        @inbounds for idx in i_start:i_stop
            sum_log_lam += log(max(lam_all[idx], 1e-12))
        end
        lam_geo = exp(sum_log_lam / Float64(nw_win))
        anchor_idx = 0
        best_dt = Inf
        @inbounds for idx in i_start:i_stop
            if sd.chan == 0 || spike_neuron[idx] == sd.chan
                dt_a = abs(spike_t[idx] - t_seed)
                if dt_a < best_dt
                    best_dt = dt_a
                    anchor_idx = idx
                end
            end
        end
        if anchor_idx == 0
            anchor_idx = i_start
        end
        s_key = (sd.chan, anchor_idx)
        if seed_cache !== nothing && haskey(seed_cache, s_key)
            if lam_geo >= seed_cache[s_key][2]
                continue
            end
        end

        # Collect ALL spikes by channel in [t_start, t_end] (assignment-independent)
        chan_spk = Dict{Int, Vector{Int}}()
        for idx in i_start:i_stop
            c = spike_neuron[idx]
            push!(get!(chan_spk, c, Int[]), idx)
        end

        length(chan_spk) < req_chans && continue

        # Per-channel CUSUM + 3-step responsibility-EM candidate packets
        cand_pkts = @NamedTuple{chan::Int, spikes::Vector{Int}, mu::Float64, var::Float64, a_post::Float64, llr::Float64, nw::Int, net_evidence::Float64}[]

        partner_chan_pen = log(max(1.0, Float64(N_channels - 1) / 2.0))
        for (c, spk_list) in chan_spk
            length(spk_list) < 2 && continue
            rel_t = Float64[spike_t[s] - t_seed for s in spk_list]
            lam_curr = Float64[lam_all[s] for s in spk_list]

            ok, mu_p, sig_p, a_p, llr_p, nw_p = cusum_fit_top_packet(
                rel_t, lam_curr, 1.0, 0.0, tau_ref; use_gap=false
            )
            !ok && continue

            net_ev = llr_p - (1.0 + 1.5 * log(Float64(max(1, nw_p))) + partner_chan_pen)
            net_ev <= 0.0 && continue
            win_r = 3.5 * sig_p
            win_spks = Int[spk_list[j] for j in eachindex(rel_t) if abs(rel_t[j] - mu_p) <= win_r]
            push!(cand_pkts, (chan=c, spikes=win_spks, mu=mu_p, var=sig_p * sig_p, a_post=a_p, llr=llr_p, nw=nw_p, net_evidence=net_ev))
        end

        length(cand_pkts) < req_pkts && continue
        K_cand = length(cand_pkts)

        # Sort candidate packets by descending net log-evidence
        sort!(cand_pkts, by=p -> p.net_evidence, rev=true)

        # Prefix search maximizing amortized net log-evidence under data-driven E_max
        best_k = 0
        best_E_net = -Inf
        best_pkts = Packet[]
        best_tax_total = 0.0
        best_llr_sum = 0.0
        best_tax_dict = 0.0
        best_M_slots = 1.0
        best_log_comb = 0.0

        T_span_data = isempty(spike_t) ? T_total : max(spike_t[end] - spike_t[1], 1e-6)
        max_prefix = min(K_cand, 50)
        for k in req_pkts:max_prefix
            prefix = cand_pkts[1:k]
            if req_chans > 1
                n_distinct = length(Set(p.chan for p in prefix))
                n_distinct < req_chans && continue
            end

            pkts_cand = [
                Packet(p, prefix[p].chan, prefix[p].mu, prefix[p].var, prefix[p].a_post)
                for p in 1:k
            ]
            temp_m = PurePacketMotif(0, pkts_cand, R_current, N_channels)
            update_motif_bounds!(temp_m; bg_rates=bg_rates)

            mu_bar_cand = compute_motif_mu_center(temp_m.packets)
            delta_tau = compute_motif_timing_resolution(temp_m.packets)
            W_cand = max(temp_m.W_window, 4.0 * delta_tau)
            M_slots = max(1.0, T_span_data / max(delta_tau, 1e-6))
            N_e_cand = sum(prefix[p].nw for p in 1:k)
            log_comb = loggamma(K_cand + 1) - loggamma(k + 1) - loggamma(K_cand - k + 1)

            N_total_ch = sum(chan_counts[c] for c in keys(temp_m.chan_to_packets); init=0)
            A_sum_cand = sum(prefix[p].a_post for p in 1:k)
            E_max = max(1.0, min(T_span_data / (2.0 * W_cand), Float64(N_total_ch) / max(A_sum_cand, 1e-6)))
            occ_density_cand = (Float64(length(occurrences)) + E_max) / max(T_span_data, 1e-6)

            tax_pkt_cont = sum(
                begin
                    pkt_c = temp_m.packets[p]
                    c_p = pkt_c.channel
                    bg_r_c = (c_p <= length(bg_rates)) ? bg_rates[c_p] : 0.5
                    sig_c = sqrt(pkt_c.var)
                    ex_rate_c, ov_sum_c = compute_same_channel_interference(pkt_c.mu, sig_c, c_p, temp_m.packets, temp_m.chan_to_packets; exclude_pkt_id=p)
                    compute_packet_continuous_and_gap_tax(
                        pkt_c.mu, sig_c, mu_bar_cand, prefix[p].nw;
                        occ_density=occ_density_cand, bg_rate=bg_r_c, a_p=prefix[p].a_post,
                        extra_rate=ex_rate_c, overlap_sum=ov_sum_c
                    )
                end
                for p in 1:k
            )
            tax_chan = -compute_motif_channel_log_prior(temp_m.chan_to_packets, N_channels)
            tax_dict = tax_pkt_cont + tax_chan

            tax_total = if occam_motif !== nothing
                occam_motif
            else
                (tax_dict + log_comb) / E_max + log(max(1.0, M_slots / E_max)) + 1.0 + 0.5 * log(Float64(max(1, N_e_cand)))
            end

            llr_sum = sum(prefix[p].llr for p in 1:k)
            E_net = llr_sum - tax_total

            if E_net > best_E_net
                best_E_net = E_net
                best_k = k
                best_pkts = pkts_cand
                best_tax_total = tax_total
                best_llr_sum = llr_sum
                best_tax_dict = tax_dict
                best_M_slots = M_slots
                best_log_comb = log_comb
            end
        end

        if seed_cache !== nothing && isfinite(best_E_net) && best_E_net <= 0.0
            D_rej = -best_E_net
            seed_cache[s_key] = (lam_geo, lam_geo * exp(-D_rej / Float64(max(1, nw_win))))
        end

        # Verify actual occurrences across the recording before accepting birth (when occam_motif === nothing)
        kept_taus = Float64[t_seed]
        if best_k >= req_pkts && best_E_net > 0.0 && occam_motif === nothing
            cand_m = PurePacketMotif(0, best_pkts, R_current, N_channels)
            update_motif_bounds!(cand_m; bg_rates=bg_rates)
            tau_min_c = max(0.0, -cand_m.delta_left)
            tau_max_c = max(tau_min_c, T_total - cand_m.delta_right)
            A_sum_c = sum(p.mass for p in best_pkts; init=0.0)
            sig_max_c = maximum(sqrt(p.var) for p in best_pkts)
            win_r_c = 3.5 * sig_max_c
            delta_tau_c = compute_motif_timing_resolution(best_pkts)

            v_tau_c = Float64[]; v_idx_c = Int[]
            @inbounds for s_i in 1:N_spikes
                c_s = spike_neuron[s_i]
                (1 <= c_s <= N_channels && !isempty(cand_m.chan_to_packets[c_s])) || continue
                for p_i in cand_m.chan_to_packets[c_s]
                    tv = spike_t[s_i] - best_pkts[p_i].mu
                    (tau_min_c <= tv <= tau_max_c) || continue
                    push!(v_tau_c, tv); push!(v_idx_c, s_i)
                end
            end
            if length(v_tau_c) < 2
                continue
            end
            perm_v = sortperm(v_tau_c)
            v_tau_c = v_tau_c[perm_v]; v_idx_c = v_idx_c[perm_v]
            lam_tot_c = sum((c <= length(bg_rates) ? max(bg_rates[c], min_prior) : 0.5) * length(cand_m.chan_to_packets[c]) for c in 1:N_channels if !isempty(cand_m.chan_to_packets[c]); init=0.0)

            cand_occs = Tuple{Float64, Float64, Int}[]
            @inline function check_cand_occ(a0::Int, a1::Int)
                (a1 - a0 + 1) < 2 && return
                tc = clamp(median(view(v_tau_c, a0:a1)), tau_min_c, tau_max_c)
                i_lo = searchsortedfirst(spike_t, tc + cand_m.delta_left)
                i_hi = searchsortedlast(spike_t, tc + cand_m.delta_right)
                i_lo > i_hi && return
                llr_o = -A_sum_c; cnt_o = 0
                @inbounds for j in i_lo:i_hi
                    c_j = spike_neuron[j]
                    (1 <= c_j <= N_channels && !isempty(cand_m.chan_to_packets[c_j])) || continue
                    rate_j = 0.0
                    for p_i in cand_m.chan_to_packets[c_j]
                        pkt_j = best_pkts[p_i]
                        dt_j = (spike_t[j] - tc) - pkt_j.mu
                        abs(dt_j) <= 3.5 * sqrt(pkt_j.var) || continue
                        rate_j += pkt_j.mass * exp(-0.5 * (dt_j * dt_j) / pkt_j.var) / (sqrt(2π) * sqrt(pkt_j.var))
                    end
                    if rate_j > 0.0
                        llr_o += log(1.0 + rate_j / lam_all[j])
                        cnt_o += 1
                    end
                end
                llr_o > 0.0 && cnt_o >= 2 && push!(cand_occs, (tc, llr_o, cnt_o))
            end

            exc_c = 1.0; i0_c = 1; pexc_c = 1.0; pi1_c = 1
            @inbounds for i in 2:length(v_tau_c)
                lam_prev = max(lam_tot_c, Float64(best_k) * lam_all[v_idx_c[i - 1]])
                lam_curr = max(lam_tot_c, Float64(best_k) * lam_all[v_idx_c[i]])
                en_c = exc_c + 1.0 - 0.5 * (lam_prev + lam_curr) * (v_tau_c[i] - v_tau_c[i - 1])
                if en_c < pexc_c
                    check_cand_occ(i0_c, pi1_c)
                    exc_c = 1.0; i0_c = i; pexc_c = 1.0; pi1_c = i
                else
                    exc_c = en_c
                    if exc_c > pexc_c; pexc_c = exc_c; pi1_c = i; end
                end
            end
            check_cand_occ(i0_c, pi1_c)

            sort!(cand_occs, by=x -> x[2], rev=true)
            empty!(kept_taus)
            kept_llrs = Float64[]; kept_cnts = Int[]
            sep_c = max(delta_tau_c, cand_m.delta_right - cand_m.delta_left)
            for (tc, l_o, c_o) in cand_occs
                if all(t0 -> abs(tc - t0) > sep_c, kept_taus)
                    push!(kept_taus, tc); push!(kept_llrs, l_o); push!(kept_cnts, c_o)
                end
            end
            E_found_c = length(kept_taus)
            E_found_c == 0 && continue
            T_eff_c = compute_effective_motif_duration(ou_ctx, 0, tau_min_c, tau_max_c)
            M_slots_c = max(Float64(E_found_c), T_eff_c / max(delta_tau_c, 1e-6))
            tax_occs_c = compute_motif_occurrences_tax(M_slots_c, E_found_c, kept_cnts)
            E_net_full = sum(kept_llrs) - tax_occs_c - best_tax_dict
            if E_net_full <= 0.0
                if seed_cache !== nothing
                    D_rej = -E_net_full
                    seed_cache[s_key] = (lam_geo, lam_geo * exp(-D_rej / Float64(max(1, nw_win))))
                end
                continue
            end
        end

        if best_k >= req_pkts && best_E_net > 0.0
            # Sort final chosen prefix packets chronologically by canonical latency mu_p
            sort!(best_pkts, by=p -> p.mu)
            for (new_p, pkt) in enumerate(best_pkts)
                pkt.id = new_p
            end

            # Accept birth of new motif
            new_mid = maximum(keys(motifs); init=0) + 1
            new_motif = PurePacketMotif(new_mid, best_pkts, R_current, N_channels)
            project_translational_gauge!(new_motif, trues(R_current))
            update_motif_bounds!(new_motif; bg_rates=bg_rates)
            motifs[new_mid] = new_motif

            next_eid = isempty(occurrences) ? 1 : (maximum(keys(occurrences)) + 1)
            tau_new = t_seed
            new_occ = PureOccurrence(next_eid, new_mid, tau_new, R_current, length(best_pkts); amplitude=1.0)

            # Map candidate clusters to their new canonical packet indices
            pkt_id_map = Dict{Int, Int}()
            for (new_p, pkt) in enumerate(best_pkts)
                # Find matching cluster in cand_pkts
                for orig_p in 1:best_k
                    if cand_pkts[orig_p].chan == pkt.channel && isapprox(cand_pkts[orig_p].mu, pkt.mu, atol=1e-6)
                        pkt_id_map[orig_p] = new_p
                        break
                    end
                end
            end

            for orig_p in 1:best_k
                new_p = get(pkt_id_map, orig_p, orig_p)
                for s_idx in cand_pkts[orig_p].spikes
                    assign[s_idx].event_id == 0 || continue
                    assign[s_idx] = SpikeAssignment(next_eid, new_p)
                    push!(new_occ.members, s_idx)
                    new_occ.counts[new_p] += 1
                    new_occ.sum_t[new_p] += spike_t[s_idx]
                    new_occ.sum_t2[new_p] += spike_t[s_idx]^2
                    c = cand_pkts[orig_p].chan
                    if counts_bg !== nothing && 1 <= c <= length(counts_bg)
                        counts_bg[c] = max(0, counts_bg[c] - 1)
                    end
                end
            end
            occurrences[next_eid] = new_occ
            n_motifs_birthed += 1
            if birthed_seed_info !== nothing
                birthed_seed_info[new_mid] = (sd.chan, anchor_idx, lam_geo, nw_win)
            end
            n_units = length(Set(p.channel for p in best_pkts))
            println(@sprintf("   --> [Level 3 Motif Birthed] Motif ID: %d | Packets: %d across %d units | Tau: %.2fs | Span: %.1fms (LLR: %.1f > Tax: %.1f, Net: +%.1f)",
                    new_mid, length(best_pkts), n_units, tau_new, new_motif.W_window * 1000.0, best_llr_sum, best_tax_total, best_E_net))

            # Update running explained rate lam_all at this motif's occurrences before evaluating further seeds
            for tc in kept_taus
                i_lo_u = searchsortedfirst(spike_t, tc + new_motif.delta_left)
                i_hi_u = searchsortedlast(spike_t, tc + new_motif.delta_right)
                @inbounds for j in i_lo_u:i_hi_u
                    c_j = spike_neuron[j]
                    (1 <= c_j <= N_channels && !isempty(new_motif.chan_to_packets[c_j])) || continue
                    for p_i in new_motif.chan_to_packets[c_j]
                        pkt_j = new_motif.packets[p_i]
                        dt_j = (spike_t[j] - tc) - pkt_j.mu
                        abs(dt_j) <= 3.5 * sqrt(pkt_j.var) || continue
                        rate_val = pkt_j.mass * exp(-0.5 * (dt_j * dt_j) / pkt_j.var) / (sqrt(2π) * sqrt(pkt_j.var))
                        lam_all[j] += rate_val
                        pooled_lam[j] += rate_val
                    end
                end
            end
        end
    end

    return n_motifs_birthed
end

"""
    count_candidate_clusters_in_window(spike_t, spike_neuron, assign, tau_seed, reach, T_total, sigma_prior, target_eid) -> Int

Reconstructs the candidate micro-cluster pool K_cand around tau_seed on D_bg ∪ S_{target_eid} using the exact Rayleigh separation limit.
"""
function count_candidate_clusters_in_window(
    spike_t::Vector{Float64},
    spike_neuron::Vector{Int},
    assign::Vector{SpikeAssignment},
    t_start::Float64,
    t_end::Float64,
    sigma_prior::Float64,
    target_eid::Int=0
)::Int
    delta_t_sep = 2.0 * sqrt(2.0) * sigma_prior

    i_start = searchsortedfirst(spike_t, t_start)
    i_stop = searchsortedlast(spike_t, t_end)

    chan_spk = Dict{Int, Vector{Float64}}()
    for idx in i_start:i_stop
        as = assign[idx]
        if as.event_id == 0 || as.event_id == target_eid
            c = spike_neuron[idx]
            push!(get!(chan_spk, c, Float64[]), spike_t[idx])
        end
    end

    total_clusters = 0
    for (c, times) in chan_spk
        sort!(times)
        n_cl = 1
        for j in 2:length(times)
            if times[j] - times[j-1] > delta_t_sep
                n_cl += 1
            end
        end
        total_clusters += n_cl
    end
    return total_clusters
end

function count_candidate_clusters_in_window(
    spike_t::Vector{Float64},
    spike_neuron::Vector{Int},
    assign::Vector{SpikeAssignment},
    tau_seed::Float64,
    reach::Float64,
    T_total::Float64,
    sigma_prior::Float64,
    target_eid::Int=0
)::Int
    t_start = max(0.0, tau_seed - reach)
    t_end = min(tau_seed + reach, T_total)
    return count_candidate_clusters_in_window(
        spike_t, spike_neuron, assign, t_start, t_end, sigma_prior, target_eid
    )
end

"""
    prune_dead_motifs!(
        motifs::Dict{Int, PurePacketMotif},
        occurrences::Dict{Int, PureOccurrence},
        frozen_motif_ids::Set{Int}=Set{Int}();
        spike_t::Union{Vector{Float64}, Nothing}=nothing,
        spike_neuron::Union{Vector{Int}, Nothing}=nothing,
        assign::Union{Vector{SpikeAssignment}, Nothing}=nothing,
        bg_rates::Union{Vector{Float64}, Nothing}=nothing,
        counts_bg::Union{Vector{Int}, Nothing}=nothing,
        active_mask::Union{BitVector, Nothing}=nothing,
        gamma_motif::Float64=100.0,
        alpha_c::Float64=10.0,
        beta_c::Float64=10.0,
        beta_a::Float64=1.0,
        sigma_prior::Float64=0.015,
        rng::AbstractRNG=Random.default_rng()
    )::Vector{Int}

Identifies and deletes non-frozen motifs using reversible-jump detailed balance:
1. Dead motifs with 0 active occurrences (E_m == 0) are unconditionally pruned.
2. Singleton motifs with 1 active occurrence (E_m == 1) undergo the symmetric joint
   motif death move (m, e) -> ∅. If the occurrence's marginal log-evidence cannot pay
   the P_m-packet continuous parameter Occam volume tax plus CRP motif prior:
       Δln Post = Δln M(e) - Tax_Occam(m)
   the joint jump is accepted with MH probability min(1, exp(-Δln Post) * (q_birth / q_death)),
   releasing all assigned spikes back to background.
Motifs in `frozen_motif_ids` are strictly protected and never deleted.
Returns the vector of pruned motif IDs.
"""
function prune_dead_motifs!(
    motifs::Dict{Int, PurePacketMotif},
    occurrences::Dict{Int, PureOccurrence},
    frozen_motif_ids::Set{Int}=Set{Int}();
    spike_t::Union{Vector{Float64}, Nothing}=nothing,
    spike_neuron::Union{Vector{Int}, Nothing}=nothing,
    assign::Union{Vector{SpikeAssignment}, Nothing}=nothing,
    bg_rates::Union{Vector{Float64}, Nothing}=nothing,
    counts_bg::Union{Vector{Int}, Nothing}=nothing,
    active_mask::Union{BitVector, Nothing}=nothing,
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
    T_total::Float64=25.0,
    gamma_motif::Float64=100.0,
    alpha_c::Float64=10.0,
    beta_c::Float64=10.0,
    alpha_a::Float64=1.0,
    beta_a::Float64=1.0,
    alpha_m::Float64=0.05,
    beta_m::Float64=1.0,
    sigma_prior::Float64=0.015,
    pruned_deficits::Union{Nothing, Dict{Int, Float64}}=nothing,
    rng::AbstractRNG=Random.default_rng()
)::Vector{Int}
    # 1. Map each motif to its list of active occurrences
    motif_occs = Dict{Int, Vector{PureOccurrence}}()
    for occ in values(occurrences)
        push!(get!(motif_occs, occ.motif, PureOccurrence[]), occ)
    end

    dead_mids = Int[]

    # 2. Phase 1: Unconditional pruning of motifs with E_m == 0
    for mid in collect(keys(motifs))
        mid in frozen_motif_ids && continue
        occs = get(motif_occs, mid, PureOccurrence[])
        if isempty(occs)
            push!(dead_mids, mid)
            delete!(motifs, mid)
            println(@sprintf("   --> [Level 3 Motif Pruned] Motif ID: %d (Zero Active Occurrences)", mid))
        end
    end

    # 3. Phase 2: Unified Net Log-Evidence Joint Motif Death Jump (m, {e}) -> ∅ for E_m >= 1
    if assign !== nothing && spike_t !== nothing && bg_rates !== nothing
        n_bg_spikes = count(a -> a.event_id == 0, assign)
        candidate_mids = [
            mid for mid in keys(motifs)
            if mid ∉ frozen_motif_ids && !isempty(get(motif_occs, mid, PureOccurrence[]))
        ]
        n_candidates = length(candidate_mids)

        if n_candidates > 0 && n_bg_spikes > 0
            # Proposal ratio: q(birth) / q(death) = (1 / n_bg_spikes) / (1 / n_candidates)
            #                                     = n_candidates / n_bg_spikes
            log_q_ratio = log(Float64(n_candidates) / Float64(n_bg_spikes))
            E_total = length(occurrences)

            for mid in candidate_mids
                !haskey(motifs, mid) && continue
                m = motifs[mid]
                occs = get(motif_occs, mid, PureOccurrence[])
                isempty(occs) && continue
                E_m = length(occs)

                P_m = length(m.packets)
                update_motif_bounds!(m; bg_rates=bg_rates)
                W_eff = max(m.W_window, 6.0 * sigma_prior)
                tax_crp = log(max(1.0, Float64(E_total)) / max(1e-6, gamma_motif))
                N_chans = (bg_rates !== nothing) ? length(bg_rates) : length(m.chan_to_packets)
                tax_chan = -compute_motif_channel_log_prior(m.chan_to_packets, N_chans)
                mu_bar_m = compute_motif_mu_center(m.packets)
                occ_density_live = Float64(E_total) / max(T_total, 1e-6)
                tax_pkt_cont = sum(
                    begin
                        N_p = sum(occ.counts[p] for occ in occs; init=0)
                        pkt_m = m.packets[p]
                        c_p = pkt_m.channel
                        bg_r_m = (bg_rates !== nothing && c_p <= length(bg_rates)) ? bg_rates[c_p] : -1.0
                        sig_m = sqrt(pkt_m.var)
                        ex_rate_m, ov_sum_m = compute_same_channel_interference(pkt_m.mu, sig_m, c_p, m.packets, m.chan_to_packets; exclude_pkt_id=p)
                        compute_packet_continuous_and_gap_tax(pkt_m.mu, sig_m, mu_bar_m, N_p; E_occ=Float64(E_m), occ_density=occ_density_live, bg_rate=bg_r_m, a_p=pkt_m.mass, extra_rate=ex_rate_m, overlap_sum=ov_sum_m)
                    end
                    for p in 1:P_m
                )
                tax_dict = max(0.0, tax_crp) + tax_pkt_cont + tax_chan

                if E_m == 1
                    # Guard 2 & 3: Evaluate exact combinatorial model prior
                    # across singleton E_m == 1 on reference pool D_bg ∪ S_{anchor}.
                    anchor_occ = occs[1]
                    reach = max(W_eff, 0.75)
                    K_cand = count_candidate_clusters_in_window(
                        spike_t, spike_neuron, assign, anchor_occ.tau, reach, T_total, sigma_prior, anchor_occ.id
                    )
                    if K_cand < P_m
                        continue # Reversibility guard: single-step birth unreachable (alpha_death = 0)
                    end
                    log_comb = loggamma(K_cand + 1) - loggamma(P_m + 1) - loggamma(K_cand - P_m + 1)
                    tax_dict += log_comb
                end

                n_tot_occ_spk = sum(length(occ.members) for occ in occs)
                log_q_ratio = log(max(1.0, Float64(n_tot_occ_spk)) * Float64(n_candidates) / Float64(n_bg_spikes + n_tot_occ_spk))

                tau_min = max(0.0, -m.delta_left)
                tau_max = max(tau_min, T_total - m.delta_right)
                T_eff_m = compute_effective_motif_duration(ou_ctx, mid, tau_min, tau_max)
                delta_tau = compute_motif_timing_resolution(m.packets; sigma_prior=sigma_prior)
                M_slots = max(Float64(E_m), T_eff_m / max(delta_tau, 1e-6))
                tax_occs_total = compute_motif_occurrences_tax(M_slots, E_m, (length(occ.members) for occ in occs))

                mask = active_mask !== nothing ? active_mask : trues(size(m.W, 1))
                net_occ_evidence = -tax_occs_total

                for occ in occs
                    delta_ln_M = calc_marginal_log_evidence(
                        m, occ.counts, occ.members, occ.tau, occ.u,
                        spike_t, assign, bg_rates, mask;
                        ou_ctx=ou_ctx
                    )
                    y_m = evaluate_motif_log_intensity(ou_ctx, mid, occ.tau)
                    net_occ_evidence += (delta_ln_M + y_m)
                end

                # Net log-evidence of keeping the motif:
                # E_net = \sum_e [ Δln M(e) + y_m(τ_e) - Tax_Occam(e) ] - Tax_dict(m)
                E_net = net_occ_evidence - tax_dict

                # Soft stochastic death only when net evidence favors removing (E_net < 0)
                ln_R_death = -E_net

                if ln_R_death > 0.0 && rand(rng) < (1.0 - exp(-ln_R_death))
                    # Accept symmetric joint death jump: release all assigned spikes to background and delete m
                    for occ in occs
                        for s_idx in occ.members
                            assign[s_idx] = SpikeAssignment(0, 0)
                            if counts_bg !== nothing && spike_neuron !== nothing
                                c = spike_neuron[s_idx]
                                if 1 <= c <= length(counts_bg)
                                    counts_bg[c] += 1
                                end
                            end
                        end
                        delete!(occurrences, occ.id)
                    end
                    delete!(motifs, mid)
                    push!(dead_mids, mid)
                    if pruned_deficits !== nothing
                        pruned_deficits[mid] = max(0.0, -E_net)
                    end
                    println(@sprintf("   --> [Level 3 Motif Pruned] Motif ID: %d (Joint Motif Death: E_net: %.1f < 0 | Ev: %.1f, DictTax: %.1f)",
                            mid, E_net, net_occ_evidence, tax_dict))
                end
            end
        end
    end

    return dead_mids
end
