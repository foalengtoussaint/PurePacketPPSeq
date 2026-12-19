using Random, Printf, Statistics, SpecialFunctions, PurePacketPPSeq

const EULER_GAMMA = 0.5772156649015329
const SIG_MIN = 0.003

# 1. Exact Dickman tail table for unit-rate shot-noise S_i = S_{i-1} * exp(-du) + 1
function build_dickman_table(; x_max::Float64=25.0, dx::Float64=0.001)
    n = round(Int, x_max / dx)
    step_1 = round(Int, 1.0 / dx)
    rho = Vector{Float64}(undef, n + 1)
    R = Vector{Float64}(undef, n + 1)
    for i in 1:(step_1 + 1)
        rho[i] = 1.0
        R[i] = (i - 1) * dx
    end
    for i in (step_1 + 2):(n + 1)
        x = (i - 1) * dx
        rho[i] = max(0.0, (R[i - 1] + 0.5 * dx * rho[i - 1] - R[i - step_1]) / (x - 0.5 * dx))
        R[i] = R[i - 1] + 0.5 * dx * (rho[i - 1] + rho[i])
    end
    tail = Vector{Float64}(undef, n + 1)
    c = exp(-EULER_GAMMA)
    tail[n + 1] = 0.0
    for i in n:-1:1
        tail[i] = tail[i + 1] + 0.5 * dx * (rho[i] + rho[i + 1]) * c
    end
    return (dx=dx, x_max=x_max, tail=tail)
end

const DICKMAN_TBL = build_dickman_table()

@inline function dickman_tail(s::Float64)::Float64
    x = s - 1.0
    x <= 0.0 && return 1.0
    x >= DICKMAN_TBL.x_max && return 0.0
    pos = x / DICKMAN_TBL.dx + 1.0
    i0 = floor(Int, pos)
    frac = pos - i0
    return DICKMAN_TBL.tail[i0] * (1.0 - frac) + DICKMAN_TBL.tail[i0 + 1] * frac
end

# Exact bin-free peak excess K_hat and natural cutoff S*
function compute_dickman_excess(S::Vector{Float64})
    n = length(S)
    Ss = sort(S; rev=true)
    best_K = 0.0; best_k = 0; best_S = Inf; best_exp = 0.0
    @inbounds for k in 1:n
        s = Ss[k]
        ex = Float64(n) * dickman_tail(s)
        d = Float64(k) - ex
        if d > best_K
            best_K = d; best_k = k; best_S = s; best_exp = ex
        end
    end
    return (K_hat=best_K, k_star=best_k, S_star=best_S, exp_star=best_exp)
end

# Exact weighted median (minimizes sum_p w_p |mu_p - mu_bar|)
function weighted_median(vals::Vector{Float64}, wts::Vector{Float64})::Float64
    isempty(vals) && return 0.0
    length(vals) == 1 && return vals[1]
    ord = sortperm(vals)
    tot = sum(wts)
    tot <= 0.0 && return mean(vals)
    half = 0.5 * tot
    acc = 0.0
    for idx in ord
        acc += wts[idx]
        if acc >= half
            return vals[idx]
        end
    end
    return vals[ord[end]]
end

# Fast incremental forward refresh of pooled S starting at spike index start_idx
function refresh_S_from!(S::Vector{Float64}, spike_t::Vector{Float64}, lam_pool::Vector{Float64}, start_idx::Int)
    n = length(S)
    i = max(2, start_idx)
    @inbounds while i <= n
        dt = max(0.0, spike_t[i] - spike_t[i - 1])
        lm = 0.5 * (lam_pool[i - 1] + lam_pool[i])
        s_new = S[i - 1] * exp(-lm * dt) + 1.0
        if i > start_idx + 2 && abs(s_new - S[i]) < 1e-4
            break
        end
        S[i] = s_new
        i += 1
    end
end

# Sample one packet directly from the exact one-neuron posterior inside ±8/lam_0
# Uses exact coupled prior: exp(-a - sqrt(2pi)*lam_0*sig - gap_cost) under d(gap) * d(log sig) * da
# and live rate lam_all (not just bg_rates) so already-explained spikes aren't stolen.
function fit_single_channel_packet(
    t_anchor::Float64,
    chan::Int,
    chan_spks::Vector{Int},
    spike_t::Vector{Float64},
    lam_all::Vector{Float64},
    bg_rate::Float64,
    occ_density::Float64,
    rng::AbstractRNG;
    E_occ::Float64=1.0,
    extra_rate::Float64=0.0,
    overlap_sum::Float64=0.0,
    exclude_mask::Union{Nothing, BitVector}=nothing,
    n_mh::Int=80,
    burn::Int=40
)
    isempty(chan_spks) && return nothing
    reach = 8.0 / max(bg_rate, 0.25)
    t_lo = t_anchor - reach
    t_hi = t_anchor + reach
    i_lo = searchsortedfirst(chan_spks, t_lo, lt=(idx, tgt) -> spike_t[idx] < tgt)
    i_hi = searchsortedlast(chan_spks, t_hi, lt=(tgt, idx) -> tgt < spike_t[idx])
    i_lo > i_hi && return nothing

    ts_loc = Float64[]
    ls_loc = Float64[]
    @inbounds for j in i_lo:i_hi
        si = chan_spks[j]
        if exclude_mask !== nothing && exclude_mask[si]
            continue
        end
        push!(ts_loc, spike_t[si] - t_anchor)
        push!(ls_loc, max(lam_all[si], 1e-6))
    end
    n_loc = length(ts_loc)
    n_loc == 0 && return nothing

    function log_post_eval(mu_v, sig_v, a_v)
        (a_v <= 1e-4 || sig_v < SIG_MIN) && return (-Inf, 0, -Inf)
        slot_w = sqrt(2π) * sig_v
        nc = a_v / slot_w
        inv_2s2 = 0.5 / (sig_v * sig_v)
        llr = -a_v; nw = 0
        @inbounds for j in 1:n_loc
            dt = ts_loc[j] - mu_v
            abs(dt) <= 4.0 * sig_v || continue
            b = nc * exp(-dt * dt * inv_2s2)
            llr += log1p(b / ls_loc[j])
            nw += 1
        end
        nw == 0 && return (-Inf, 0, -Inf)
        mu_bg = bg_rate * slot_w
        cost_gap = PurePacketPPSeq.compute_packet_continuous_and_gap_tax(
            abs(mu_v), sig_v, 0.0, nw;
            E_occ=E_occ, occ_density=occ_density, bg_rate=bg_rate, a_p=a_v,
            extra_rate=extra_rate, overlap_sum=overlap_sum
        )
        return (llr - mu_bg - cost_gap, nw, llr)
    end

    # Initialize directly at the spike closest to t_anchor (no loop/max over all spikes)
    idx0 = argmin(abs.(ts_loc))
    mu = ts_loc[idx0]; sig = 0.015; a = 1.0
    lp, nw, llr = log_post_eval(mu, sig, a)
    if !isfinite(lp)
        sig = 0.025; a = 1.5
        lp, nw, llr = log_post_eval(mu, sig, a)
    end
    !isfinite(lp) && return nothing

    # Short MH draw from the exact coupled posterior under d(mu) * d(log sig) * da
    step_mu = 0.03
    for _ in 1:(burn + n_mh)
        mu_p = mu + step_mu * randn(rng)
        ls_p = log(sig) + 0.4 * randn(rng)
        la_p = log(a) + 0.4 * randn(rng)
        sig_p = exp(ls_p); a_p = exp(la_p)
        lp_p, nw_p, llr_p = log_post_eval(mu_p, sig_p, a_p)
        if isfinite(lp_p) && log(rand(rng)) < (lp_p + la_p) - (lp + log(a))
            mu = mu_p; sig = sig_p; a = a_p; lp = lp_p; nw = nw_p; llr = llr_p
        end
    end
    return (chan=chan, mu=mu, sig=sig, a=a, nw=nw, llr=llr, score=lp)
end

# Soft logistic (Glauber) acceptance probability
@inline sigmoid(x::Float64)::Float64 = x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : (ex = exp(x); ex / (1.0 + ex))

# Build a candidate motif anchored at (t_s, c_s) using +/- 8/lam_0 per-neuron posterior against lam_all
function propose_motif_at_spike(
    s_idx::Int,
    ds::SpikeDataset,
    lam_all::Vector{Float64},
    bg_rates::Vector{Float64},
    occ_density::Float64,
    new_mid::Int,
    R_max::Int,
    rng::AbstractRNG
)
    t_s = ds.t[s_idx]
    c_s = ds.neuron[s_idx]
    N_ch = ds.N_channels

    # 1. Sample 1 packet per neuron directly from the coupled posterior inside +/- 8/lam_0
    cands = NamedTuple[]
    for c in 1:N_ch
        res = fit_single_channel_packet(t_s, c, ds.chan_to_spikes[c], ds.t, lam_all, max(bg_rates[c], 1e-4), occ_density, rng)
        res === nothing && continue
        push!(cands, res)
    end
    isempty(cands) && return nothing

    # Keep anchor channel first, sort others by descending posterior score
    sort!(cands, by=r -> (r.chan == c_s ? Inf : r.score), rev=true)
    # 2. Choose active channels using exact E_max-amortized motif cost (matching m3_motif.jl:321)
    T_span = ds.T_total
    best_k = 0; best_E_net = -Inf; best_pkts = Packet[]; best_mu_med = 0.0
    best_tax_dict = 0.0; best_E_max = 1.0; best_N_tot_ch = 1; best_ev_birth = 0.0
    max_k = min(length(cands), 20)
    for k in 1:max_k
        prefix = cands[1:k]
        pkts_c = [Packet(p, r.chan, r.mu, r.sig^2, r.a) for (p, r) in enumerate(prefix)]
        mu_c = PurePacketPPSeq.compute_motif_mu_center(pkts_c)
        for pkt in pkts_c; pkt.mu -= mu_c; end
        temp_m = PurePacketMotif(0, pkts_c, R_max, N_ch)
        update_motif_bounds!(temp_m; bg_rates=bg_rates)
        delta_tau = PurePacketPPSeq.compute_motif_timing_resolution(temp_m.packets)
        W_cand = max(temp_m.W_window, 4.0 * delta_tau)
        M_slots = max(1.0, T_span / max(delta_tau, 1e-6))
        N_tot_ch = sum(length(ds.chan_to_spikes[r.chan]) for r in prefix; init=0)
        A_sum = sum(r.a for r in prefix)
        E_max = max(1.0, min(T_span / (2.0 * W_cand), Float64(N_tot_ch) / max(A_sum, 1e-6)))
        occ_dens_c = E_max / max(T_span, 1e-6)
        tax_pkt = 0.0; llr_sum = 0.0; nw_sum = 0
        for (p, r) in enumerate(prefix)
            sw_p = sqrt(2π) * r.sig
            llr_sum += r.llr
            nw_sum += r.nw
            tax_pkt += bg_rates[r.chan] * sw_p + PurePacketPPSeq.compute_packet_continuous_and_gap_tax(
                pkts_c[p].mu, r.sig, 0.0, r.nw;
                E_occ=1.0, occ_density=occ_dens_c, bg_rate=max(bg_rates[r.chan], 1e-12), a_p=r.a
            )
        end
        tax_chan = -PurePacketPPSeq.compute_motif_channel_log_prior(temp_m.chan_to_packets, N_ch)
        tax_dict = tax_pkt + tax_chan
        tax_amort = tax_dict / E_max + log(max(1.0, M_slots / E_max)) + 1.0 + 0.5 * log(Float64(max(1, nw_sum)))
        E_net = llr_sum - tax_amort
        if E_net > best_E_net
            best_E_net = E_net
            best_k = k
            best_pkts = pkts_c
            best_mu_med = mu_c
            best_tax_dict = tax_dict
            best_E_max = E_max
            best_N_tot_ch = max(1, N_tot_ch)
            best_ev_birth = llr_sum - (log(max(1.0, M_slots / E_max)) + 1.0 + 0.5 * log(Float64(max(1, nw_sum))))
        end
    end
    (best_k < 2 || best_E_net <= 0.0) && return nothing

    sort!(best_pkts, by=p -> p.mu)
    for (p, pkt) in enumerate(best_pkts); pkt.id = p; end
    m = PurePacketMotif(new_mid, best_pkts, R_max, N_ch)
    update_motif_bounds!(m; bg_rates=bg_rates)
    tau_new = clamp(t_s + best_mu_med, max(0.0, -m.delta_left), max(0.0, ds.T_total - m.delta_right))
    return (motif=m, tau=tau_new, score=best_E_net, tax_dict=best_tax_dict, E_max=best_E_max, N_tot_ch=best_N_tot_ch, ev_birth=best_ev_birth)
end

# Run the unified descending-S spike-driven prototype
function run_prototype(label::String, ds::SpikeDataset; sweeps::Int=10, seed::Int=42)
    rng = MersenneTwister(seed)
    t_start_all = time()
    model = initialize_scratch_model(ds, Dict{Int, PurePacketMotif}(); R_init=1)
    model.ou_ctx.channel_region .= 1
    PurePacketPPSeq.update_local_200spk_bg!(model.ou_ctx, model.bg_rates, model.assign, ds.t, ds.neuron, ds.T_total)

    N_spk = length(ds.t)
    N_ch = ds.N_channels
    ou_ctx = model.ou_ctx
    bg_rates = model.bg_rates
    motifs = model.motifs
    occurrences = model.occurrences
    assign = model.assign

    # Maintain live per-spike background rate lam_bg, live per-spike total lam_all, and live pooled lam_pool
    lam_bg = Vector{Float64}(undef, N_spk)
    lam_pool_bg = Vector{Float64}(undef, N_spk)
    lam_all = Vector{Float64}(undef, N_spk)
    lam_pool = Vector{Float64}(undef, N_spk)
    S = Vector{Float64}(undef, N_spk)

    function rebuild_rates_and_S!()
        base_tot = sum(bg_rates)
        @inbounds for i in 1:N_spk
            c = ds.neuron[i]; t = ds.t[i]
            b = clamp(floor(Int, t / ou_ctx.dt_net) + 1, 1, ou_ctx.B_net)
            lb = max(exp(PurePacketPPSeq.evaluate_background_log_intensity(ou_ctx, bg_rates, c, t)), 1e-6)
            lam_bg[i] = lb
            lam_all[i] = lb
            lp = max(base_tot * exp(ou_ctx.x_region[1, b]), 1e-6)
            lam_pool_bg[i] = lp
            lam_pool[i] = lp
        end
        for occ in values(occurrences)
            haskey(motifs, occ.motif) || continue
            m = motifs[occ.motif]
            for pkt in m.packets
                sig = sqrt(pkt.var); inv_2s2 = 0.5 / pkt.var; nc = occ.amplitude * pkt.mass / (sqrt(2π) * sig)
                t_pred = occ.tau + pkt.mu
                il = searchsortedfirst(ds.t, t_pred - 3.5 * sig)
                ir = searchsortedlast(ds.t, t_pred + 3.5 * sig)
                @inbounds for i in il:ir
                    dt = ds.t[i] - t_pred
                    rv = nc * exp(-dt * dt * inv_2s2)
                    lam_pool[i] += rv
                    ds.neuron[i] == pkt.channel && (lam_all[i] += rv)
                end
            end
        end
        S[1] = 2.0
        @inbounds for i in 2:N_spk
            dt = max(0.0, ds.t[i] - ds.t[i - 1])
            lm = 0.5 * (lam_pool[i - 1] + lam_pool[i])
            S[i] = S[i - 1] * exp(-lm * dt) + 1.0
        end
    end

    function add_occ_to_rates!(occ::PureOccurrence, m::PurePacketMotif; sign::Float64=1.0, refresh::Bool=true)
        first_idx = N_spk
        for pkt in m.packets
            sig = sqrt(pkt.var); inv_2s2 = 0.5 / pkt.var; nc = sign * occ.amplitude * pkt.mass / (sqrt(2π) * sig)
            t_pred = occ.tau + pkt.mu
            il = searchsortedfirst(ds.t, t_pred - 3.5 * sig)
            ir = searchsortedlast(ds.t, t_pred + 3.5 * sig)
            il < first_idx && (first_idx = il)
            @inbounds for i in il:ir
                dt = ds.t[i] - t_pred
                rv = nc * exp(-dt * dt * inv_2s2)
                lam_pool[i] = max(lam_pool_bg[i], lam_pool[i] + rv)
                ds.neuron[i] == pkt.channel && (lam_all[i] = max(lam_bg[i], lam_all[i] + rv))
            end
        end
        refresh && refresh_S_from!(S, ds.t, lam_pool, first_idx)
    end

    # Score an occurrence against current (unmasked) lam_all using the exact same formula as Move 3
    function score_occ_against_lam(tau_c::Float64, amp::Float64, m::PurePacketMotif, E_m::Int)::Float64
        delta_tau = PurePacketPPSeq.compute_motif_timing_resolution(m.packets)
        M_slots = max(Float64(max(1, E_m)), ds.T_total / max(delta_tau, 1e-6))
        A_m = sum(p.mass for p in m.packets; init=0.0)
        il = searchsortedfirst(ds.t, tau_c + m.delta_left)
        ir = searchsortedlast(ds.t, tau_c + m.delta_right)
        llr = -amp * A_m; n_sp = 0
        @inbounds for j in il:ir
            cj = ds.neuron[j]
            (cj <= N_ch && !isempty(m.chan_to_packets[cj])) || continue
            rv = 0.0
            for q in m.chan_to_packets[cj]
                pkt = m.packets[q]; dt = (ds.t[j] - tau_c) - pkt.mu
                abs(dt) <= 3.5 * sqrt(pkt.var) || continue
                rv += amp * pkt.mass * exp(-0.5 * dt^2 / pkt.var) / (sqrt(2π) * sqrt(pkt.var))
            end
            if rv > 0.0
                llr += log1p(rv / max(lam_all[j], 1e-6))
                n_sp += 1
            end
        end
        n_sp == 0 && return -Inf
        tax_occ = PurePacketPPSeq.compute_occurrence_slot_tax(M_slots, max(0, E_m - 1), n_sp)
        return llr - tax_occ
    end

    println(@sprintf("\n================ %s (%d units, %d spikes, T=%.1f s) ================",
        label, N_ch, N_spk, ds.T_total)); flush(stdout)

    next_mid = 1; next_eid = 1
    for sw in 1:sweeps
        t0_sw = time()
        rebuild_rates_and_S!()
        ex = compute_dickman_excess(S)
        # Gate motif birth cleanly by whether K_hat exceeds Poisson noise (~2 * sqrt(N))
        has_global_excess = ex.K_hat > 2.0 * sqrt(Float64(N_spk))

        # Index motifs by channel
        chan_to_motifs = [Int[] for _ in 1:N_ch]
        for (mid, m) in motifs
            for c in unique(p.channel for p in m.packets)
                push!(chan_to_motifs[c], mid)
            end
        end
        motif_occs_tau = Dict{Int, Vector{Tuple{Float64, Int}}}(mid => Tuple{Float64, Int}[] for mid in keys(motifs))
        all_occs_tau = Tuple{Float64, Int}[]
        max_abs_delta = 0.0
        for (mid, m) in motifs
            max_abs_delta = max(max_abs_delta, abs(m.delta_left), abs(m.delta_right))
        end
        for (eid, o) in occurrences
            if haskey(motif_occs_tau, o.motif)
                push!(motif_occs_tau[o.motif], (o.tau, eid))
                push!(all_occs_tau, (o.tau, eid))
            end
        end
        for v in values(motif_occs_tau)
            sort!(v)
        end
        sort!(all_occs_tau)

        # Additive sufficient statistics per motif: (n, s1, s2, c_tot) for O(P) online posterior updates
        # Initialized once at sweep start from current assignments; updated incrementally as new spikes/occs arrive.
        motif_stats = Dict{Int, NamedTuple{(:n, :s1, :s2, :c_tot), Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Float64}}}()
        for (mid, m) in motifs
            np = length(m.packets)
            motif_stats[mid] = (n=zeros(np), s1=zeros(np), s2=zeros(np), c_tot=0.0)
        end
        for o in values(occurrences)
            haskey(motif_stats, o.motif) || continue
            st = motif_stats[o.motif]
            motif_stats[o.motif] = (n=st.n, s1=st.s1, s2=st.s2, c_tot=st.c_tot + o.amplitude)
        end
        for i in 1:N_spk
            eid = assign[i].event_id; p = assign[i].packet_idx
            (eid > 0 && haskey(occurrences, eid)) || continue
            o = occurrences[eid]
            haskey(motif_stats, o.motif) || continue
            st = motif_stats[o.motif]
            if 1 <= p <= length(st.n)
                dt = ds.t[i] - o.tau
                st.n[p] += 1.0
                st.s1[p] += dt
                st.s2[p] += dt * dt
            end
        end

        function online_update_motif!(mid::Int; update_params::Bool=true)
            m = motifs[mid]; st = motif_stats[mid]
            ct = max(st.c_tot, 1e-6)
            if update_params
                for (p, pkt) in enumerate(m.packets)
                    np = st.n[p]
                    # Coupled natural prior on mass: exp(-a) => Gamma(n_p + 1, rate = c_tot + 1)
                    pkt.mass = max((np + 1.0) / (ct + 1.0), 1e-6)
                    if np >= 1.0
                        pkt.mu = st.s1[p] / np
                    end
                    if np >= 2.0
                        ss = max(0.0, st.s2[p] - (st.s1[p] * st.s1[p]) / np)
                        # Regularized with prior width floor to prevent single-pair collapse
                        pkt.var = max(1e-6, (ss + pkt.var) / (np + 1.0))
                    end
                end
                PurePacketPPSeq.update_motif_bounds!(m; bg_rates=bg_rates)
                max_abs_delta = max(max_abs_delta, abs(m.delta_left), abs(m.delta_right))
            end
        end

        n_m_birth = 0; n_o_birth = 0; n_p_birth = 0; n_swaps = 0; n_assign = 0; n_tried_m = 0; n_tried_m_asgn = 0; n_killed_in_sw = 0; n_occ_kill_in_sw = 0; n_pkt_kill_in_sw = 0
        checked_occ = Set{Int}()
        checked_pkt = Set{Tuple{Int, Int}}()

        # Score packet p of motif mid against live lam_all (exact mirror of Move 4)
        function score_packet_against_lam(mid_p::Int, p_idx::Int)::Float64
            haskey(motifs, mid_p) || return -Inf
            m_p = motifs[mid_p]
            (1 <= p_idx <= length(m_p.packets)) || return -Inf
            length(m_p.packets) <= 2 && return Inf # keep at least 2 packets per motif
            ol_p = get(motif_occs_tau, mid_p, Tuple{Float64, Int}[])
            isempty(ol_p) && return -Inf
            pkt_p = m_p.packets[p_idx]
            c_p = pkt_p.channel
            sig_p = sqrt(pkt_p.var); inv_2s2 = 0.5 / pkt_p.var
            norm_c = pkt_p.mass / (sqrt(2π) * sig_p)
            ch_spks_p = ds.chan_to_spikes[c_p]
            st_p = get(motif_stats, mid_p, nothing)
            n_tot_p = st_p !== nothing && p_idx <= length(st_p.n) ? round(Int, st_p.n[p_idx]) : 0
            c_tot_p = st_p !== nothing ? max(st_p.c_tot, 1e-6) : Float64(length(ol_p))

            llr_p = -c_tot_p * pkt_p.mass
            for (tk, ek) in ol_p
                haskey(occurrences, ek) || continue
                amp_k = occurrences[ek].amplitude
                t_pred = tk + pkt_p.mu
                j0 = searchsortedfirst(ch_spks_p, t_pred - 3.5 * sig_p, lt=(a, b) -> ds.t[a] < b)
                j1 = searchsortedlast(ch_spks_p, t_pred + 3.5 * sig_p, lt=(a, b) -> a < ds.t[b])
                @inbounds for j_ptr in j0:j1
                    j = ch_spks_p[j_ptr]
                    (assign[j].event_id == 0 || (assign[j].event_id == ek && assign[j].packet_idx == p_idx)) || continue
                    dt_j = (ds.t[j] - tk) - pkt_p.mu
                    rv = amp_k * norm_c * exp(-dt_j * dt_j * inv_2s2)
                    denom = max(lam_all[j] - (assign[j].event_id == ek && assign[j].packet_idx == p_idx ? rv : 0.0), lam_bg[j], 1e-6)
                    llr_p += log1p(rv / denom)
                end
            end
            lp_with = PurePacketPPSeq.compute_motif_channel_log_prior(m_p.chan_to_packets, N_ch)
            filter!(x -> x != p_idx, m_p.chan_to_packets[c_p])
            lp_without = PurePacketPPSeq.compute_motif_channel_log_prior(m_p.chan_to_packets, N_ch)
            push!(m_p.chan_to_packets[c_p], p_idx)
            gap_d = minimum((abs(pkt_p.mu - pq.mu) for pq in m_p.packets if pq.id != pkt_p.id); init=abs(pkt_p.mu))
            occ_dens_p = Float64(length(occurrences)) / max(ds.T_total, 1e-6)
            cost_gap = PurePacketPPSeq.compute_packet_continuous_and_gap_tax(
                gap_d, sig_p, 0.0, max(1, n_tot_p);
                E_occ=c_tot_p, occ_density=occ_dens_p, bg_rate=max(bg_rates[c_p], 1e-12), a_p=pkt_p.mass
            )
            delta_prior = (lp_with - lp_without) - pkt_p.mass - sqrt(2π) * bg_rates[c_p] * sig_p - cost_gap
            return llr_p + delta_prior
        end

        function drop_packet_in_sweep!(mid_p::Int, p_drop::Int; ev_drop::Float64=0.0)
            haskey(motifs, mid_p) || return
            m_p = motifs[mid_p]
            (1 <= p_drop <= length(m_p.packets)) || return
            pkt_d = m_p.packets[p_drop]
            c_d = pkt_d.channel
            sig_d = sqrt(pkt_d.var); inv_2s2 = 0.5 / pkt_d.var
            norm_c = pkt_d.mass / (sqrt(2π) * sig_d)
            ch_spks_d = ds.chan_to_spikes[c_d]
            first_rel = N_spk
            for (tk, ek) in get(motif_occs_tau, mid_p, Tuple{Float64, Int}[])
                haskey(occurrences, ek) || continue
                ok = occurrences[ek]
                t_pred = tk + pkt_d.mu
                j0 = searchsortedfirst(ch_spks_d, t_pred - 3.5 * sig_d, lt=(a, b) -> ds.t[a] < b)
                j1 = searchsortedlast(ch_spks_d, t_pred + 3.5 * sig_d, lt=(a, b) -> a < ds.t[b])
                @inbounds for j_ptr in j0:j1
                    j = ch_spks_d[j_ptr]
                    dt_j = (ds.t[j] - tk) - pkt_d.mu
                    rv = ok.amplitude * norm_c * exp(-dt_j * dt_j * inv_2s2)
                    lam_all[j] = max(lam_bg[j], lam_all[j] - rv)
                    lam_pool[j] = max(lam_pool_bg[j], lam_pool[j] - rv)
                    j < first_rel && (first_rel = j)
                end
                il_o = searchsortedfirst(ds.t, tk + m_p.delta_left)
                ir_o = searchsortedlast(ds.t, tk + m_p.delta_right)
                @inbounds for j in il_o:ir_o
                    if assign[j].event_id == ek
                        pj = assign[j].packet_idx
                        if pj == p_drop
                            assign[j] = SpikeAssignment(0, 0)
                        elseif pj > p_drop
                            assign[j] = SpikeAssignment(ek, pj - 1)
                        end
                    end
                end
                if p_drop <= length(ok.counts)
                    deleteat!(ok.counts, p_drop); deleteat!(ok.sum_t, p_drop); deleteat!(ok.sum_t2, p_drop)
                end
            end
            deleteat!(m_p.packets, p_drop)
            for (q, pq) in enumerate(m_p.packets); pq.id = q; end
            for v in m_p.chan_to_packets; empty!(v); end
            fill!(m_p.chan_active, false)
            for (q, pq) in enumerate(m_p.packets)
                push!(m_p.chan_to_packets[pq.channel], q)
                m_p.chan_active[pq.channel] = true
            end
            if !m_p.chan_active[c_d] && c_d <= N_ch
                filter!(x -> x != mid_p, chan_to_motifs[c_d])
            end
            keep_cols = [q for q in 1:size(m_p.W, 2) if q != p_drop]
            m_p.W = isempty(keep_cols) ? zeros(size(m_p.W, 1), 0) : m_p.W[:, keep_cols]
            if haskey(motif_stats, mid_p)
                st_p = motif_stats[mid_p]
                if p_drop <= length(st_p.n)
                    deleteat!(st_p.n, p_drop); deleteat!(st_p.s1, p_drop); deleteat!(st_p.s2, p_drop)
                end
            end
            if haskey(motif_decay, mid_p)
                md_p = motif_decay[mid_p]
                motif_decay[mid_p] = (n_seen=md_p.n_seen, N_tot_ch=md_p.N_tot_ch, E_max=md_p.E_max, ev=md_p.ev - ev_drop, tax_dict=md_p.tax_dict)
            end
            # Remap checked_pkt indices for q > p_drop on mid_p
            new_cp = Tuple{Int, Int}[]
            for (mm, qq) in checked_pkt
                if mm == mid_p
                    qq < p_drop && push!(new_cp, (mm, qq))
                    qq > p_drop && push!(new_cp, (mm, qq - 1))
                else
                    push!(new_cp, (mm, qq))
                end
            end
            empty!(checked_pkt); union!(checked_pkt, new_cp)
            if isempty(m_p.packets)
                kill_motif_in_sweep!(mid_p)
            else
                PurePacketPPSeq.update_motif_bounds!(m_p; bg_rates=bg_rates)
                max_abs_delta = max(max_abs_delta, abs(m_p.delta_left), abs(m_p.delta_right))
                refresh_S_from!(S, ds.t, lam_pool, first_rel)
            end
            n_pkt_kill_in_sw += 1
        end
        motif_decay = Dict{Int, NamedTuple{(:n_seen, :N_tot_ch, :E_max, :ev, :tax_dict), Tuple{Int, Int, Float64, Float64, Float64}}}()
        # Initialize carried-over motifs at f=1 (E_hat = E_cur) under the same unified in-sweep rule
        for (mid_c, m_c) in motifs
            ol_c = get(motif_occs_tau, mid_c, Tuple{Float64, Int}[])
            isempty(ol_c) && continue
            occ_dens_c = Float64(length(occurrences)) / max(ds.T_total, 1e-6)
            E_c = length(ol_c)
            tax_ch_c = -PurePacketPPSeq.compute_motif_channel_log_prior(m_c.chan_to_packets, N_ch)
            tax_pkt_c = 0.0
            for pq in m_c.packets
                sw_q = sqrt(2π) * sqrt(pq.var)
                gap_q = minimum((abs(pq.mu - pr.mu) for pr in m_c.packets if pr.id != pq.id); init=abs(pq.mu))
                tax_pkt_c += bg_rates[pq.channel] * sw_q + PurePacketPPSeq.compute_packet_continuous_and_gap_tax(
                    gap_q, sqrt(pq.var), 0.0, max(1, round(Int, pq.mass * E_c));
                    E_occ=Float64(E_c), occ_density=occ_dens_c, bg_rate=max(bg_rates[pq.channel], 1e-12), a_p=pq.mass
                )
            end
            ev_c = 0.0
            for (_, eid_c) in ol_c
                haskey(occurrences, eid_c) || continue
                oc = occurrences[eid_c]
                add_occ_to_rates!(oc, m_c; sign=-1.0, refresh=false)
                sc = score_occ_against_lam(oc.tau, oc.amplitude, m_c, E_c)
                isfinite(sc) && (ev_c += sc)
                add_occ_to_rates!(oc, m_c; sign=1.0, refresh=false)
            end
            N_ch_c = max(1, sum(length(ds.chan_to_spikes[ch]) for ch in unique(p.channel for p in m_c.packets); init=0))
            motif_decay[mid_c] = (n_seen=N_ch_c, N_tot_ch=N_ch_c, E_max=1.0, ev=ev_c, tax_dict=tax_ch_c + tax_pkt_c)
        end

        function kill_motif_in_sweep!(mid_k::Int)
            haskey(motifs, mid_k) || return
            mk = motifs[mid_k]
            occs_k = copy(get(motif_occs_tau, mid_k, Tuple{Float64, Int}[]))
            first_rel = N_spk
            for (tau_k, eid_k) in occs_k
                if haskey(occurrences, eid_k)
                    ok = occurrences[eid_k]
                    add_occ_to_rates!(ok, mk; sign=-1.0, refresh=false)
                    il_k = searchsortedfirst(ds.t, ok.tau + mk.delta_left)
                    ir_k = searchsortedlast(ds.t, ok.tau + mk.delta_right)
                    il_k < first_rel && (first_rel = il_k)
                    @inbounds for j in il_k:ir_k
                        assign[j].event_id == eid_k && (assign[j] = SpikeAssignment(0, 0))
                    end
                    delete!(occurrences, eid_k)
                end
                idx_all = searchsortedfirst(all_occs_tau, (tau_k, eid_k))
                if idx_all <= length(all_occs_tau) && all_occs_tau[idx_all] == (tau_k, eid_k)
                    deleteat!(all_occs_tau, idx_all)
                end
            end
            for ch_del in unique(p.channel for p in mk.packets)
                ch_del <= N_ch && filter!(x -> x != mid_k, chan_to_motifs[ch_del])
            end
            delete!(motif_occs_tau, mid_k)
            delete!(motif_stats, mid_k)
            delete!(motif_decay, mid_k)
            delete!(motifs, mid_k)
            refresh_S_from!(S, ds.t, lam_pool, first_rel)
            n_killed_in_sw += 1
        end

        # Release an occurrence's assigned spikes back to background (assumes it is already unmasked from rates)
        function release_old_occ!(old_eid::Int; ev_drop::Float64=0.0)
            haskey(occurrences, old_eid) || return
            oo = occurrences[old_eid]
            if haskey(motifs, oo.motif)
                om = motifs[oo.motif]
                st_o = get(motif_stats, oo.motif, nothing)
                il_r = searchsortedfirst(ds.t, oo.tau + om.delta_left)
                ir_r = searchsortedlast(ds.t, oo.tau + om.delta_right)
                @inbounds for j in il_r:ir_r
                    if assign[j].event_id == old_eid
                        pj = assign[j].packet_idx
                        if st_o !== nothing && 1 <= pj <= length(st_o.n)
                            dt_r = ds.t[j] - oo.tau
                            st_o.n[pj] = max(0.0, st_o.n[pj] - 1.0)
                            st_o.s1[pj] -= dt_r
                            st_o.s2[pj] = max(0.0, st_o.s2[pj] - dt_r * dt_r)
                        end
                        assign[j] = SpikeAssignment(0, 0)
                    end
                end
                if st_o !== nothing
                    motif_stats[oo.motif] = (n=st_o.n, s1=st_o.s1, s2=st_o.s2, c_tot=max(0.0, st_o.c_tot - oo.amplitude))
                end
                if haskey(motif_decay, oo.motif)
                    md_r = motif_decay[oo.motif]
                    motif_decay[oo.motif] = (n_seen=md_r.n_seen, N_tot_ch=md_r.N_tot_ch, E_max=md_r.E_max, ev=md_r.ev - ev_drop, tax_dict=md_r.tax_dict)
                end
                if haskey(motif_occs_tau, oo.motif)
                    filter!(x -> x[2] != old_eid, motif_occs_tau[oo.motif])
                    # Immediate zero-occurrence motif deletion (no dead weight carried through the sweep)
                    if isempty(motif_occs_tau[oo.motif])
                        for ch_del in unique(p.channel for p in om.packets)
                            ch_del <= N_ch && filter!(x -> x != oo.motif, chan_to_motifs[ch_del])
                        end
                        delete!(motif_occs_tau, oo.motif)
                        delete!(motif_stats, oo.motif)
                        delete!(motif_decay, oo.motif)
                        delete!(motifs, oo.motif)
                    end
                end
            end
            idx_all = searchsortedfirst(all_occs_tau, (oo.tau, old_eid))
            if idx_all <= length(all_occs_tau) && all_occs_tau[idx_all] == (oo.tau, old_eid)
                deleteat!(all_occs_tau, idx_all)
            end
            delete!(occurrences, old_eid)
        end
        # Walk spikes in descending order of surprise S_s
        order = sortperm(S; rev=true)
        # Also cap max motif births attempted only by natural Dickman trigger (no artificial top-K)
        for s_idx in order
            t_s = ds.t[s_idx]; c_s = ds.neuron[s_idx]
            # Exact Gamma-Poisson in-sweep decay for newly born motifs on channel c_s
            if !isempty(motif_decay) && !isempty(chan_to_motifs[c_s])
                to_kill = Int[]
                for mid_d in chan_to_motifs[c_s]
                    haskey(motif_decay, mid_d) || continue
                    haskey(motifs, mid_d) || continue
                    md = motif_decay[mid_d]
                    n_s_new = md.n_seen + 1
                    motif_decay[mid_d] = (n_seen=n_s_new, N_tot_ch=md.N_tot_ch, E_max=md.E_max, ev=md.ev, tax_dict=md.tax_dict)
                    E_cur = length(get(motif_occs_tau, mid_d, Tuple{Float64, Int}[]))
                    if E_cur == 0
                        push!(to_kill, mid_d)
                    else
                        f = clamp(Float64(n_s_new) / Float64(md.N_tot_ch), 0.0, 1.0)
                        E_hat = md.E_max <= 1.0 ? Float64(E_cur) : Float64(E_cur) + (1.0 - f) * Float64(E_cur) / (1.0 / (md.E_max - 1.0) + f)
                        if rand(rng) < sigmoid(-(md.ev - Float64(E_cur) * (md.tax_dict / E_hat)))
                            push!(to_kill, mid_d)
                        end
                    end
                end
                for mid_k in to_kill
                    kill_motif_in_sweep!(mid_k)
                end
            end
            S_live = S[s_idx]
            old_eid = assign[s_idx].event_id
            old_occ = (old_eid > 0 && haskey(occurrences, old_eid)) ? occurrences[old_eid] : nothing
            old_mid = old_occ !== nothing ? old_occ.motif : 0
            old_m = (old_mid > 0 && haskey(motifs, old_mid)) ? motifs[old_mid] : nothing
            # Evaluate Move 1 (bg: ΔlnP = 0), Move 2 (existing occ), Move 3 (new occ)
            labels_m = Tuple{Int, Int, Int}[] # (kind: 0=bg, 1=assign, 2=new_occ, 3=new_pkt; eid_or_mid; pkt_idx)
            dlps = Float64[]
            push!(labels_m, (0, 0, 0)); push!(dlps, 0.0)

            # Temporarily unmask old_occ once if s_idx is assigned, so Move 3/4/5 score the exact counterfactual
            old_dlp = 0.0
            unmasked_old = false
            if old_occ !== nothing && old_m !== nothing
                add_occ_to_rates!(old_occ, old_m; sign=-1.0, refresh=false)
                unmasked_old = true
                old_dlp = score_occ_against_lam(old_occ.tau, old_occ.amplitude, old_m, length(get(motif_occs_tau, old_mid, [])))
                !isfinite(old_dlp) && (old_dlp = 0.0)
            end

            # Move 2: single O(log E) binary search on all_occs_tau for existing occurrences overlapping t_s
            if !isempty(all_occs_tau) && max_abs_delta > 0.0
                il_m2 = searchsortedfirst(all_occs_tau, (t_s - max_abs_delta, 0))
                ir_m2 = searchsortedlast(all_occs_tau, (t_s + max_abs_delta, typemax(Int)))
                @inbounds for idx_m2 in il_m2:ir_m2
                    tau_e, eid_e = all_occs_tau[idx_m2]
                    haskey(occurrences, eid_e) || continue
                    occ_e = occurrences[eid_e]
                    haskey(motifs, occ_e.motif) || continue
                    m = motifs[occ_e.motif]
                    (tau_e + m.delta_left <= t_s <= tau_e + m.delta_right) || continue
                    isempty(m.chan_to_packets[c_s]) && continue
                    for p in m.chan_to_packets[c_s]
                        pkt = m.packets[p]; sig = sqrt(pkt.var)
                        dt = t_s - (tau_e + pkt.mu)
                        abs(dt) <= 3.5 * sig || continue
                        rv = occ_e.amplitude * pkt.mass * exp(-0.5 * dt^2 / pkt.var) / (sqrt(2π) * sig)
                        rv > 0.0 || continue
                        push!(labels_m, (1, eid_e, p))
                        push!(dlps, log(rv) - log(lam_bg[s_idx]))
                    end
                end
            end

            # Move 3: new occurrence at implied onset tau = t_s - mu_p (O(log E) too_close check on sorted motif_occs_tau)
            best_new_occ = (mid=0, tau=0.0, dlp=-Inf, c_e=1.0, n_sp=0)
            for mid in chan_to_motifs[c_s]
                haskey(motifs, mid) || continue
                m = motifs[mid]
                (unmasked_old && mid == old_mid) && continue
                mo_vec = motif_occs_tau[mid]
                E_m = length(mo_vec)
                delta_tau = PurePacketPPSeq.compute_motif_timing_resolution(m.packets)
                min_sep = max(delta_tau, m.delta_right - m.delta_left)
                M_slots = max(Float64(E_m + 1), ds.T_total / max(delta_tau, 1e-6))
                A_m = sum(p.mass for p in m.packets; init=0.0)
                for p in m.chan_to_packets[c_s]
                    tau_c = clamp(t_s - m.packets[p].mu, max(0.0, -m.delta_left), max(0.0, ds.T_total - m.delta_right))
                    idx_tc = searchsortedfirst(mo_vec, (tau_c, 0))
                    too_close = (idx_tc <= E_m && abs(mo_vec[idx_tc][1] - tau_c) < min_sep) ||
                                (idx_tc > 1 && abs(mo_vec[idx_tc - 1][1] - tau_c) < min_sep)
                    too_close && continue
                    il = searchsortedfirst(ds.t, tau_c + m.delta_left)
                    ir = searchsortedlast(ds.t, tau_c + m.delta_right)
                    llr = -A_m; n_sp = 0
                    @inbounds for j in il:ir
                        cj = ds.neuron[j]
                        (cj <= N_ch && !isempty(m.chan_to_packets[cj])) || continue
                        rv = 0.0
                        for q in m.chan_to_packets[cj]
                            pkt = m.packets[q]; dt = (ds.t[j] - tau_c) - pkt.mu
                            abs(dt) <= 3.5 * sqrt(pkt.var) || continue
                            rv += pkt.mass * exp(-0.5 * dt^2 / pkt.var) / (sqrt(2π) * sqrt(pkt.var))
                        end
                        if rv > 0.0
                            llr += log1p(rv / max(lam_all[j], 1e-6))
                            n_sp += 1
                        end
                    end
                    if n_sp >= 2
                        tax_occ = PurePacketPPSeq.compute_occurrence_slot_tax(M_slots, E_m, n_sp)
                        dlp = (llr - tax_occ) - old_dlp
                        if dlp > best_new_occ.dlp
                            best_new_occ = (mid=mid, tau=tau_c, dlp=dlp, c_e=1.0, n_sp=n_sp)
                        end
                    end
                end
            end
            if best_new_occ.mid > 0
                push!(labels_m, (2, best_new_occ.mid, 0))
                push!(dlps, best_new_occ.dlp)
            end

            # Move 4: propose adding a new packet on (c_s, mu = t_s - tau_e) to a nearby existing motif (reversible on old_occ spikes)
            best_new_pkt = (mid=0, mu=0.0, var=1e-4, mass=0.0, dlp=-Inf, n_tot=0)
            if has_global_excess && S_live > ex.S_star && !isempty(all_occs_tau)
                win_search = 0.25
                il_occ = searchsortedfirst(all_occs_tau, (t_s - win_search, 0))
                ir_occ = searchsortedlast(all_occs_tau, (t_s + win_search, typemax(Int)))
                seen_mids = Set{Int}()
                ch_spks_cs = ds.chan_to_spikes[c_s]
                for idx_o in il_occ:ir_occ
                    tau_e, eid_e = all_occs_tau[idx_o]
                    haskey(occurrences, eid_e) || continue
                    mid = occurrences[eid_e].motif
                    (mid in seen_mids || !haskey(motifs, mid)) && continue
                    push!(seen_mids, mid)
                    m = motifs[mid]
                    ol_tau = motif_occs_tau[mid]
                    length(ol_tau) >= 2 || continue
                    mu_c = t_s - tau_e
                    # Skip if motif already has a packet on c_s overlapping mu_c
                    overlaps_existing = false
                    for q in m.chan_to_packets[c_s]
                        pkt_q = m.packets[q]
                        if abs(mu_c - pkt_q.mu) <= 3.5 * sqrt(pkt_q.var) + 0.015
                            overlaps_existing = true; break
                        end
                    end
                    overlaps_existing && continue
                    # Gather unassigned spikes on c_s across all occurrences of mid near mu_c
                    dts_rel = Float64[]
                    c_tot_m = 0.0
                    for (tk, ek) in ol_tau
                        haskey(occurrences, ek) || continue
                        c_tot_m += occurrences[ek].amplitude
                        t_pred = tk + mu_c
                        j0 = searchsortedfirst(ch_spks_cs, t_pred - 0.04, lt=(a, b) -> ds.t[a] < b)
                        j1 = searchsortedlast(ch_spks_cs, t_pred + 0.04, lt=(a, b) -> a < ds.t[b])
                        @inbounds for j_ptr in j0:j1
                            j = ch_spks_cs[j_ptr]
                            (assign[j].event_id == 0 || (unmasked_old && assign[j].event_id == old_eid && old_mid != mid)) || continue
                            push!(dts_rel, ds.t[j] - tk)
                        end
                    end
                    n_tot = length(dts_rel)
                    n_tot >= 2 || continue
                    mu_est = mean(dts_rel)
                    var_est = max(1e-6, var(dts_rel; corrected=false))
                    sig_est = sqrt(var_est)
                    mass_est = max((n_tot + 1.0) / (c_tot_m + 1.0), 1e-6)
                    # Exact pooled LLR against live lam_all
                    llr_p = -c_tot_m * mass_est
                    inv_2s2 = 0.5 / var_est
                    norm_c = mass_est / (sqrt(2π) * sig_est)
                    for (tk, ek) in ol_tau
                        haskey(occurrences, ek) || continue
                        amp_k = occurrences[ek].amplitude
                        t_pred = tk + mu_est
                        j0 = searchsortedfirst(ch_spks_cs, t_pred - 3.5 * sig_est, lt=(a, b) -> ds.t[a] < b)
                        j1 = searchsortedlast(ch_spks_cs, t_pred + 3.5 * sig_est, lt=(a, b) -> a < ds.t[b])
                        @inbounds for j_ptr in j0:j1
                            j = ch_spks_cs[j_ptr]
                            (assign[j].event_id == 0 || (unmasked_old && assign[j].event_id == old_eid && old_mid != mid)) || continue
                            dt_j = (ds.t[j] - tk) - mu_est
                            rv = amp_k * norm_c * exp(-dt_j * dt_j * inv_2s2)
                            llr_p += log1p(rv / max(lam_all[j], 1e-6))
                        end
                    end
                    # Exact channel/packet prior delta + coupled packet/gap prior (no arbitrary -2.0 constant)
                    lp_old = PurePacketPPSeq.compute_motif_channel_log_prior(m.chan_to_packets, N_ch)
                    push!(m.chan_to_packets[c_s], length(m.packets) + 1)
                    lp_new = PurePacketPPSeq.compute_motif_channel_log_prior(m.chan_to_packets, N_ch)
                    pop!(m.chan_to_packets[c_s])
                    gap_d = minimum(abs(mu_est - pq.mu) for pq in m.packets; init=abs(mu_est))
                    occ_dens_m = Float64(length(occurrences)) / max(ds.T_total, 1e-6)
                    cost_gap = PurePacketPPSeq.compute_packet_continuous_and_gap_tax(
                        gap_d, sig_est, 0.0, n_tot;
                        E_occ=c_tot_m, occ_density=occ_dens_m, bg_rate=bg_rates[c_s], a_p=mass_est
                    )
                    delta_prior = (lp_new - lp_old) - mass_est - sqrt(2π) * bg_rates[c_s] * sig_est - cost_gap
                    dlp_p = llr_p + delta_prior
                    if dlp_p > best_new_pkt.dlp
                        best_new_pkt = (mid=mid, mu=mu_est, var=var_est, mass=mass_est, dlp=dlp_p, n_tot=n_tot)
                    end
                end
            end
            if best_new_pkt.mid > 0 && best_new_pkt.dlp > 0.0
                push!(labels_m, (3, best_new_pkt.mid, 0))
                push!(dlps, best_new_pkt.dlp)
            end

            # Softmax sample across exact ΔlnP moves
            m_dlp = maximum(dlps)
            ws = [exp(d - m_dlp) for d in dlps]
            u_r = rand(rng) * sum(ws)
            pick = 1; acc_w = 0.0
            for idx in eachindex(ws)
                acc_w += ws[idx]
                if acc_w >= u_r; pick = idx; break; end
            end
            kind, target_id, pkt_id = labels_m[pick]
            if kind == 1
                prev = assign[s_idx]
                assign[s_idx] = SpikeAssignment(target_id, pkt_id)
                if prev.event_id != target_id || prev.packet_idx != pkt_id
                    if prev.event_id > 0 && haskey(occurrences, prev.event_id)
                        op = occurrences[prev.event_id]
                        if haskey(motif_stats, op.motif) && 1 <= prev.packet_idx <= length(motif_stats[op.motif].n)
                            stp = motif_stats[op.motif]; dtp = ds.t[s_idx] - op.tau
                            stp.n[prev.packet_idx] = max(0.0, stp.n[prev.packet_idx] - 1.0)
                            stp.s1[prev.packet_idx] -= dtp
                            stp.s2[prev.packet_idx] = max(0.0, stp.s2[prev.packet_idx] - dtp * dtp)
                        end
                    end
                    if haskey(occurrences, target_id)
                        ot = occurrences[target_id]
                        if haskey(motif_stats, ot.motif) && 1 <= pkt_id <= length(motif_stats[ot.motif].n)
                            stt = motif_stats[ot.motif]; dtt = ds.t[s_idx] - ot.tau
                            stt.n[pkt_id] += 1.0
                            stt.s1[pkt_id] += dtt
                            stt.s2[pkt_id] += dtt * dtt
                        end
                    end
                end
                n_assign += 1
            elseif kind == 2
                if unmasked_old
                    release_old_occ!(old_eid; ev_drop=old_dlp)
                    unmasked_old = false
                    n_swaps += 1
                end
                m = motifs[best_new_occ.mid]
                eid = next_eid; next_eid += 1
                tau_c = best_new_occ.tau
                occ_new = PureOccurrence(eid, best_new_occ.mid, tau_c, model.R_max, length(m.packets))
                occurrences[eid] = occ_new
                push!(checked_occ, eid)
                mo_ins = motif_occs_tau[best_new_occ.mid]
                insert!(mo_ins, searchsortedfirst(mo_ins, (tau_c, eid)), (tau_c, eid))
                insert!(all_occs_tau, searchsortedfirst(all_occs_tau, (tau_c, eid)), (tau_c, eid))
                # Accumulate this new occurrence's sufficient stats and update motif immediately in O(P)
                st = motif_stats[best_new_occ.mid]
                # Assign all matching background spikes inside the new occurrence's window
                il_o = searchsortedfirst(ds.t, tau_c + m.delta_left)
                ir_o = searchsortedlast(ds.t, tau_c + m.delta_right)
                @inbounds for j in il_o:ir_o
                    assign[j].event_id == 0 || continue
                    cj = ds.neuron[j]
                    (cj <= N_ch && !isempty(m.chan_to_packets[cj])) || continue
                    best_q = 0; best_rv = 0.0
                    for q in m.chan_to_packets[cj]
                        pkt = m.packets[q]; dt = (ds.t[j] - tau_c) - pkt.mu
                        abs(dt) <= 3.5 * sqrt(pkt.var) || continue
                        rv = pkt.mass * exp(-0.5 * dt^2 / pkt.var) / (sqrt(2π) * sqrt(pkt.var))
                        if rv > best_rv; best_rv = rv; best_q = q; end
                    end
                    if best_q > 0
                        assign[j] = SpikeAssignment(eid, best_q)
                        dt_rel = ds.t[j] - tau_c
                        st.n[best_q] += 1.0
                        st.s1[best_q] += dt_rel
                        st.s2[best_q] += dt_rel * dt_rel
                    end
                end
                motif_stats[best_new_occ.mid] = (n=st.n, s1=st.s1, s2=st.s2, c_tot=st.c_tot + occ_new.amplitude)
                online_update_motif!(best_new_occ.mid)
                add_occ_to_rates!(occ_new, m; sign=1.0)
                if haskey(motif_decay, best_new_occ.mid)
                    md = motif_decay[best_new_occ.mid]
                    motif_decay[best_new_occ.mid] = (n_seen=md.n_seen, N_tot_ch=md.N_tot_ch, E_max=md.E_max, ev=md.ev + best_new_occ.dlp + old_dlp, tax_dict=md.tax_dict)
                end
                n_o_birth += 1
            elseif kind == 3
                mid_p = best_new_pkt.mid
                m = motifs[mid_p]
                new_p = length(m.packets) + 1
                pkt_new = PurePacketPPSeq.Packet(new_p, c_s, best_new_pkt.mu, best_new_pkt.var, best_new_pkt.mass)
                push!(m.packets, pkt_new)
                push!(m.chan_to_packets[c_s], new_p)
                m.W = hcat(m.W, zeros(size(m.W, 1)))
                m.chan_active[c_s] = true
                if !(mid_p in chan_to_motifs[c_s])
                    push!(chan_to_motifs[c_s], mid_p)
                end
                PurePacketPPSeq.update_motif_bounds!(m; bg_rates=bg_rates)
                max_abs_delta = max(max_abs_delta, abs(m.delta_left), abs(m.delta_right))
                st = motif_stats[mid_p]
                push!(st.n, 0.0); push!(st.s1, 0.0); push!(st.s2, 0.0)
                # Extend every existing occurrence of mid_p by 1 slot and assign matching background spikes
                sig_new = sqrt(pkt_new.var); inv_2s2 = 0.5 / pkt_new.var
                norm_c = pkt_new.mass / (sqrt(2π) * sig_new)
                ch_spks_cs = ds.chan_to_spikes[c_s]
                first_idx = N_spk
                for (tk, ek) in motif_occs_tau[mid_p]
                    haskey(occurrences, ek) || continue
                    ok = occurrences[ek]
                    push!(ok.counts, 0); push!(ok.sum_t, 0.0); push!(ok.sum_t2, 0.0)
                    t_pred = tk + pkt_new.mu
                    j0 = searchsortedfirst(ch_spks_cs, t_pred - 3.5 * sig_new, lt=(a, b) -> ds.t[a] < b)
                    j1 = searchsortedlast(ch_spks_cs, t_pred + 3.5 * sig_new, lt=(a, b) -> a < ds.t[b])
                    @inbounds for j_ptr in j0:j1
                        j = ch_spks_cs[j_ptr]
                        (assign[j].event_id == 0 || (unmasked_old && assign[j].event_id == old_eid && old_mid != mid_p)) || continue
                        dt_j = (ds.t[j] - tk) - pkt_new.mu
                        rv = ok.amplitude * norm_c * exp(-dt_j * dt_j * inv_2s2)
                        assign[j] = SpikeAssignment(ek, new_p)
                        dt_rel = ds.t[j] - tk
                        st.n[new_p] += 1.0; st.s1[new_p] += dt_rel; st.s2[new_p] += dt_rel * dt_rel
                        lam_all[j] += rv
                        lam_pool[j] += rv
                        j < first_idx && (first_idx = j)
                    end
                end
                refresh_S_from!(S, ds.t, lam_pool, first_idx)
                push!(checked_pkt, (mid_p, new_p))
                if haskey(motif_decay, mid_p)
                    md_p = motif_decay[mid_p]
                    motif_decay[mid_p] = (n_seen=md_p.n_seen, N_tot_ch=md_p.N_tot_ch, E_max=md_p.E_max, ev=md_p.ev + best_new_pkt.dlp, tax_dict=md_p.tax_dict)
                end
                n_p_birth += 1
            end

            # Move 5: unconditional live Dickman S_live trigger for new motif birth (stochastic reversible swap vs old_occ)
            if has_global_excess && S_live > ex.S_star
                p_tail = dickman_tail(S_live)
                p_trig = (ex.K_hat / Float64(N_spk)) * (1.0 - p_tail)
                if rand(rng) < p_trig
                    n_tried_m += 1
                    unmasked_old && (n_tried_m_asgn += 1)
                    occ_dens = Float64(length(occurrences)) / max(ds.T_total, 1e-6)
                    cand = propose_motif_at_spike(s_idx, ds, lam_all, bg_rates, occ_dens, next_mid, model.R_max, rng)
                    # Apples-to-apples: charge old_occ its amortized share of old_m's dictionary tax (matches cand.score)
                    old_dict_share = 0.0
                    if unmasked_old && old_m !== nothing
                        E_old_m = max(1, length(get(motif_occs_tau, old_mid, [])))
                        old_ch_lp = PurePacketPPSeq.compute_motif_channel_log_prior(old_m.chan_to_packets, N_ch)
                        old_pkt_tax = 0.0
                        for pq in old_m.packets
                            gap_q = minimum((abs(pq.mu - pr.mu) for pr in old_m.packets if pr.id != pq.id); init=abs(pq.mu))
                            old_pkt_tax += PurePacketPPSeq.compute_packet_continuous_and_gap_tax(
                                gap_q, sqrt(pq.var), 0.0, max(1, round(Int, pq.mass * E_old_m));
                                E_occ=Float64(E_old_m), occ_density=occ_dens, bg_rate=bg_rates[pq.channel], a_p=pq.mass
                            )
                        end
                        old_dict_share = (-old_ch_lp + old_pkt_tax) / Float64(E_old_m)
                    end
                    if cand !== nothing && rand(rng) < sigmoid(cand.score - (old_dlp - old_dict_share))
                        if unmasked_old
                            release_old_occ!(old_eid; ev_drop=old_dlp)
                            unmasked_old = false
                            n_swaps += 1
                        end
                        mid = next_mid; next_mid += 1
                        motifs[mid] = cand.motif
                        for c in unique(p.channel for p in cand.motif.packets)
                            push!(chan_to_motifs[c], mid)
                        end
                        eid = next_eid; next_eid += 1
                        occ0 = PureOccurrence(eid, mid, cand.tau, model.R_max, length(cand.motif.packets))
                        occurrences[eid] = occ0
                        push!(checked_occ, eid)
                        motif_occs_tau[mid] = [(cand.tau, eid)]
                        max_abs_delta = max(max_abs_delta, abs(cand.motif.delta_left), abs(cand.motif.delta_right))
                        insert!(all_occs_tau, searchsortedfirst(all_occs_tau, (cand.tau, eid)), (cand.tau, eid))
                        np0 = length(cand.motif.packets)
                        st0 = (n=zeros(np0), s1=zeros(np0), s2=zeros(np0), c_tot=occ0.amplitude)
                        il_m = searchsortedfirst(ds.t, cand.tau + cand.motif.delta_left)
                        ir_m = searchsortedlast(ds.t, cand.tau + cand.motif.delta_right)
                        @inbounds for j in il_m:ir_m
                            assign[j].event_id == 0 || continue
                            cj = ds.neuron[j]
                            (cj <= N_ch && !isempty(cand.motif.chan_to_packets[cj])) || continue
                            best_q = 0; best_rv = 0.0
                            for q in cand.motif.chan_to_packets[cj]
                                pkt = cand.motif.packets[q]; dt = (ds.t[j] - cand.tau) - pkt.mu
                                abs(dt) <= 3.5 * sqrt(pkt.var) || continue
                                rv = pkt.mass * exp(-0.5 * dt^2 / pkt.var) / (sqrt(2π) * sqrt(pkt.var))
                                if rv > best_rv; best_rv = rv; best_q = q; end
                            end
                            if best_q > 0
                                assign[j] = SpikeAssignment(eid, best_q)
                                dt_rel = ds.t[j] - cand.tau
                                st0.n[best_q] += 1.0
                                st0.s1[best_q] += dt_rel
                                st0.s2[best_q] += dt_rel * dt_rel
                            end
                        end
                        motif_stats[mid] = st0
                        for qp in 1:np0; push!(checked_pkt, (mid, qp)); end
                        motif_decay[mid] = (n_seen=0, N_tot_ch=cand.N_tot_ch, E_max=cand.E_max, ev=cand.ev_birth, tax_dict=cand.tax_dict)
                        add_occ_to_rates!(occ0, cand.motif; sign=1.0)
                        n_m_birth += 1
                    end
                end
            end

            # Restore old_occ into lam_all/lam_pool if it was unmasked and NOT replaced
            # (or stochastically kill it once per sweep via sigmoid(-old_dlp))
            if unmasked_old && old_occ !== nothing && old_m !== nothing
                if !(old_eid in checked_occ)
                    push!(checked_occ, old_eid)
                    if rand(rng) < sigmoid(-old_dlp)
                        release_old_occ!(old_eid; ev_drop=old_dlp)
                        refresh_S_from!(S, ds.t, lam_pool, max(1, searchsortedfirst(ds.t, old_occ.tau + old_m.delta_left)))
                        unmasked_old = false
                        n_occ_kill_in_sw += 1
                    end
                end
                unmasked_old && add_occ_to_rates!(old_occ, old_m; sign=1.0, refresh=false)
                # Once-per-sweep stochastic live packet check (exact mirror of Move 4)
                if unmasked_old && haskey(motifs, old_mid)
                    p_cur = assign[s_idx].packet_idx
                    if assign[s_idx].event_id == old_eid && p_cur >= 1 && p_cur <= length(motifs[old_mid].packets) && !((old_mid, p_cur) in checked_pkt)
                        push!(checked_pkt, (old_mid, p_cur))
                        dlp_pk = score_packet_against_lam(old_mid, p_cur)
                        if isfinite(dlp_pk) && rand(rng) < sigmoid(-dlp_pk)
                            drop_packet_in_sweep!(old_mid, p_cur; ev_drop=dlp_pk)
                        end
                    end
                end
            end
        end

        # Mop-up for any occurrence not yet checked this sweep, using the EXACT same score_occ_against_lam + sigmoid(-dlp)
        n_end_occ_kill = 0
        for (eid_u, occ_u) in collect(occurrences)
            eid_u in checked_occ && continue
            push!(checked_occ, eid_u)
            if !haskey(motifs, occ_u.motif)
                release_old_occ!(eid_u)
                n_end_occ_kill += 1
                continue
            end
            m_u = motifs[occ_u.motif]
            add_occ_to_rates!(occ_u, m_u; sign=-1.0, refresh=false)
            dlp_u = score_occ_against_lam(occ_u.tau, occ_u.amplitude, m_u, length(get(motif_occs_tau, occ_u.motif, Tuple{Float64, Int}[])))
            !isfinite(dlp_u) && (dlp_u = -1e6)
            if rand(rng) < sigmoid(-dlp_u)
                release_old_occ!(eid_u; ev_drop=dlp_u)
                n_end_occ_kill += 1
            else
                add_occ_to_rates!(occ_u, m_u; sign=1.0, refresh=false)
            end
        end

        # Mop-up for any packet not yet checked this sweep, using the EXACT same score_packet_against_lam + sigmoid(-dlp)
        n_end_pkt_kill = 0
        for mid_p in collect(keys(motifs))
            haskey(motifs, mid_p) || continue
            p_idx = length(motifs[mid_p].packets)
            while p_idx >= 1 && haskey(motifs, mid_p) && length(motifs[mid_p].packets) > 2
                if !((mid_p, p_idx) in checked_pkt)
                    push!(checked_pkt, (mid_p, p_idx))
                    dlp_pk = score_packet_against_lam(mid_p, p_idx)
                    if isfinite(dlp_pk) && rand(rng) < sigmoid(-dlp_pk)
                        drop_packet_in_sweep!(mid_p, p_idx; ev_drop=dlp_pk)
                        n_end_pkt_kill += 1
                    end
                end
                p_idx -= 1
            end
        end

        # Finalize any newborn motif still at f < 1 using the EXACT same sigmoid(-e_net) at f = 1 (E_hat = E_cur)
        n_end_mot_kill = 0
        for mid_f in collect(keys(motifs))
            E_f = length(get(motif_occs_tau, mid_f, Tuple{Float64, Int}[]))
            if E_f == 0
                kill_motif_in_sweep!(mid_f)
                n_end_mot_kill += 1
                continue
            end
            haskey(motif_decay, mid_f) || continue
            md_f = motif_decay[mid_f]
            if md_f.n_seen < md_f.N_tot_ch
                if rand(rng) < sigmoid(-(md_f.ev - md_f.tax_dict))
                    kill_motif_in_sweep!(mid_f)
                    n_end_mot_kill += 1
                end
            end
        end

        # Rebuild members and counts from assign
        for o in values(occurrences)
            empty!(o.members); fill!(o.counts, 0); fill!(o.sum_t, 0.0); fill!(o.sum_t2, 0.0)
        end
        for i in 1:N_spk
            eid = assign[i].event_id; p = assign[i].packet_idx
            if eid > 0 && haskey(occurrences, eid)
                o = occurrences[eid]
                if 1 <= p <= length(o.counts)
                    push!(o.members, i); o.counts[p] += 1; o.sum_t[p] += ds.t[i]; o.sum_t2[p] += ds.t[i]^2
                else
                    assign[i] = SpikeAssignment(0, 0)
                end
            end
        end

        # End-of-sweep updates + 3 exact gauge normalizations
        for (mid, m) in motifs
            ol = [o for o in values(occurrences) if o.motif == mid]
            isempty(ol) && continue
            PurePacketPPSeq.sample_packet_masses!(m, ol; ou_ctx=ou_ctx, rng=rng) # normalizes mean(c_e)==1
            PurePacketPPSeq.update_packet_corridors!(m, ol, model.ard_state.active_mask; anchor_origin=false, damp=0.3)
            # Weighted-median timing gauge
            wts = Float64[]; mus = Float64[]
            for p in m.packets
                slot_w_p = sqrt(2π) * sqrt(p.var)
                eta = log1p(max(bg_rates[p.channel], 1e-12) * slot_w_p / max(p.mass, 1e-6))
                push!(wts, eta / slot_w_p); push!(mus, p.mu)
            end
            mu_med = weighted_median(mus, wts)
            for p in m.packets; p.mu -= mu_med; end
            for o in ol; o.tau = clamp(o.tau + mu_med, 0.0, ds.T_total); end
            PurePacketPPSeq.update_motif_bounds!(m; bg_rates=bg_rates)
        end

        # Background update (log-mean-exp normalized local 200-spike rate)
        PurePacketPPSeq.update_local_200spk_bg!(ou_ctx, bg_rates, assign, ds.t, ds.neuron, ds.T_total)
        n_fg = count(a -> a.event_id > 0, assign)
        println(@sprintf("[sw=%2d] K_hat=%5.0f (S*=%.2f) | +m=%3d -m=%3d +o=%2d -o=%2d +p=%2d -p=%2d sw=%2d | end(-p=%d -o=%d -m=%d) | live: M=%2d E=%3d fg=%4d (%.2f%%) | %.2f s",
            sw, ex.K_hat, isfinite(ex.S_star) ? ex.S_star : 0.0, n_m_birth, n_killed_in_sw, n_o_birth, n_occ_kill_in_sw, n_p_birth, n_pkt_kill_in_sw, n_swaps,
            n_end_pkt_kill, n_end_occ_kill, n_end_mot_kill,
            length(motifs), length(occurrences), n_fg, 100.0*n_fg/N_spk, time() - t0_sw)); flush(stdout)
    end

    println(@sprintf("--- Final motifs (%s, total %.1f s) ---", label, time() - t_start_all))
    rebuild_rates_and_S!()
    ex_fin = compute_dickman_excess(S)
    for mid in sort(collect(keys(motifs)))
        m = motifs[mid]
        ol = [o for o in values(occurrences) if o.motif == mid]
        chs = sort(unique(p.channel for p in m.packets))
        s_vals = Float64[]
        for o in ol, idx in o.members
            push!(s_vals, S[idx])
        end
        if !isempty(s_vals)
            pct_above = 100.0 * count(>(ex_fin.S_star), s_vals) / length(s_vals)
            println(@sprintf("  Motif %3d: E=%2d, P=%2d, chs=%s | S_live: med=%.2f p90=%.2f max=%.2f (%.1f%% > S*=%.2f)",
                mid, length(ol), length(m.packets), string(chs),
                median(s_vals), quantile(s_vals, 0.9), maximum(s_vals), pct_above, ex_fin.S_star))
        else
            println(@sprintf("  Motif %3d: E=%2d, P=%2d, chs=%s", mid, length(ol), length(m.packets), string(chs)))
        end
        for (p, pkt) in enumerate(m.packets)
            np = sum(o.counts[p] for o in ol; init=0)
            println(@sprintf("    p=%2d ch=%3d | mu=%+7.3fs sig=%6.1fms | mass=%.3f | n=%3d",
                p, pkt.channel, pkt.mu, 1000.0 * sqrt(pkt.var), pkt.mass, np))
        end
    end
end

# Dataset 1: Pure Poisson (100 units, 300 s, no motifs)
let
    rng = MersenneTwister(123)
    N_units = 100; T_s = 300.0
    spk_t = Float64[]; spk_c = Int[]
    for c in 1:N_units
        t = 0.0
        while true
            t += -log(rand(rng)) / 1.76; t >= T_s && break
            push!(spk_t, t); push!(spk_c, c)
        end
    end
    pr = sortperm(spk_t)
    ds_p = SpikeDataset(spk_t[pr], spk_c[pr]; N_channels=N_units, T_total=T_s)
    run_prototype("PURE POISSON (0 motifs)", ds_p; sweeps=6, seed=1)
end

# Dataset 2: CP-like shifting-background synthetic WITH 6 motifs
let
    rng = MersenneTwister(42)
    N_units = 100; T_s = 300.0
    spk_t = Float64[]; spk_c = Int[]
    rate_mult(t) = begin
        m = exp(0.5 * sin(2π * t / 45.0) + 0.4 * cos(2π * t / 73.0))
        ((40.0 <= t <= 75.0) || (160.0 <= t <= 200.0)) && (m *= 2.5)
        (100.0 <= t <= 130.0) && (m *= 0.45)
        m
    end
    for c in 1:N_units
        t = 0.0
        while true
            t += -log(rand(rng)) / 6.0; t >= T_s && break
            rand(rng) < rate_mult(t) / 5.0 && (push!(spk_t, t); push!(spk_c, c))
        end
    end
    for spec in [
        (chs=[1,2,3,4,5], taus=collect(range(10.0,290.0;length=25)), dt=0.025),
        (chs=[11,12,13,14,15], taus=collect(range(15.0,285.0;length=22)), dt=0.030),
        (chs=[21,22,23,24,25], taus=collect(range(12.0,292.0;length=20)), dt=0.020),
        (chs=[31,32,33,34,35], taus=collect(range(18.0,288.0;length=28)), dt=0.035),
        (chs=[41,42,43,44,45], taus=collect(range(8.0,295.0;length=30)), dt=0.025),
        (chs=[51,52,53,54,55], taus=collect(range(20.0,280.0;length=24)), dt=0.030),
    ], tau in spec.taus, (p, c) in enumerate(spec.chs)
        k = 1 + (rand(rng) < 0.6 ? 1 : 0)
        for _ in 1:k
            t = tau + (p - 1) * spec.dt + 0.008 * randn(rng)
            0.0 < t < T_s && (push!(spk_t, t); push!(spk_c, c))
        end
    end
    pr = sortperm(spk_t)
    ds_s = SpikeDataset(spk_t[pr], spk_c[pr]; N_channels=N_units, T_total=T_s)
    run_prototype("SYNTHETIC (6 motifs, shifting bg)", ds_s; sweeps=10, seed=42)
end
