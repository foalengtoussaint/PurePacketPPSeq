# mechanisms/m2_carrier.jl - Level m=2 Sequence Carrier Composition & Dynamic Envelopes
#
# Generative Role:
# - Composes individual emission packets (m=1) into ordered spatiotemporal sequence carriers.
# - Evaluates continuous dynamic bounding envelopes [delta_left, delta_right] and physical span W_eff.
# - Manages carrier occurrence life cycles: candidate birth via continuous Rao score fields,
#   competitive overwrites, and Occam marginal log-evidence pruning.

const SequenceCarrier = PurePacketMotif

function PurePacketMotif(id::Int, packets::Vector{Packet}, R_max::Int, N_channels::Int; W_window::Float64=0.0)
    P = length(packets)
    W = zeros(Float64, R_max, P)
    c2p = [Int[] for _ in 1:N_channels]
    for (p, pkt) in enumerate(packets)
        push!(c2p[pkt.channel], p)
    end
    chan_active = falses(N_channels)
    chan_bounds = fill((0.0, 0.0), N_channels)
    m = PurePacketMotif(id, packets, W, c2p, W_window, 0.0, 0.0, chan_active, chan_bounds)
    update_motif_bounds!(m)
    return m
end

"""
    update_motif_bounds!(m::PurePacketMotif, lambda_min::Vector{Float64}=Float64[]; bg_rates=nothing, kappa=4.0, kappa_u=3.0)

Dynamically computes:
1. Channel-Local Bounding Envelopes: m.chan_bounds[k] = (delta_left_k, delta_right_k).
2. Global Dynamic Bounding Envelope: [m.delta_left, m.delta_right].
3. Active Channel BitVector: m.chan_active[k].
4. Physical Occam Footprint: m.W_window = max(m.delta_right - m.delta_left, 0.0).
"""
function update_motif_bounds!(
    m::PurePacketMotif,
    lambda_min::Vector{Float64}=Float64[];
    bg_rates::Union{Nothing, Vector{Float64}}=nothing,
    kappa::Float64=4.0,
    kappa_u::Float64=3.0
)
    N_chans = length(m.chan_to_packets)
    if length(m.chan_active) != N_chans
        m.chan_active = falses(N_chans)
        m.chan_bounds = fill((0.0, 0.0), N_chans)
    else
        fill!(m.chan_active, false)
    end

    if isempty(m.packets)
        m.delta_left = 0.0
        m.delta_right = 0.0
        m.W_window = 0.0
        fill!(m.chan_bounds, (0.0, 0.0))
        return m
    end

    R = size(m.W, 1)
    global_left = Inf
    global_right = -Inf

    for k in 1:N_chans
        pkts_k = m.chan_to_packets[k]
        if isempty(pkts_k)
            m.chan_bounds[k] = (0.0, 0.0)
        else
            m.chan_active[k] = true
            c_left = Inf
            c_right = -Inf
            lam0 = (bg_rates !== nothing && k <= length(bg_rates)) ? max(bg_rates[k], 1e-12) : 0.5
            for p in pkts_k
                pkt = m.packets[p]
                sig = sqrt(max(pkt.var, 1e-8))

                if bg_rates !== nothing
                    snr_p = pkt.mass / (sqrt(2π) * sig * lam0)
                    R_p = (snr_p > 1.0) ? (sig * sqrt(2.0 * log(snr_p))) : 0.0
                    R_eff = max(R_p, sig)
                else
                    R_eff = kappa * sig
                end

                var_def = 0.0
                if R > 0 && !isempty(lambda_min)
                    for r in 1:min(R, length(lambda_min))
                        var_def += (m.W[r, p]^2) / max(lambda_min[r], 1e-6)
                    end
                end
                delta_p = kappa_u * sqrt(var_def)
                left_p = pkt.mu - R_eff - delta_p
                right_p = pkt.mu + R_eff + delta_p
                c_left = min(c_left, left_p)
                c_right = max(c_right, right_p)
            end
            m.chan_bounds[k] = (c_left, c_right)
            global_left = min(global_left, c_left)
            global_right = max(global_right, c_right)
        end
    end

    m.delta_left = global_left
    m.delta_right = global_right
    m.W_window = isfinite(global_right - global_left) ? max(global_right - global_left, 0.0) : 0.0
    return m
end

const update_channel_bounds! = update_motif_bounds!

function update_all_motif_bounds!(motifs::Dict{Int, PurePacketMotif}; bg_rates=nothing, kappa::Float64=4.0, kappa_u::Float64=3.0)
    for m in values(motifs)
        update_motif_bounds!(m; bg_rates=bg_rates, kappa=kappa, kappa_u=kappa_u)
    end
end

function update_all_motif_bounds!(motifs::Dict{Int, PurePacketMotif}, legacy_arg; bg_rates=nothing, kappa::Float64=4.0, kappa_u::Float64=3.0)
    update_all_motif_bounds!(motifs; bg_rates=bg_rates, kappa=kappa, kappa_u=kappa_u)
end

function rebuild_inverted_index!(m::PurePacketMotif, N_channels::Int)
    if length(m.chan_to_packets) != N_channels
        m.chan_to_packets = [Int[] for _ in 1:N_channels]
    else
        for c in 1:N_channels
            empty!(m.chan_to_packets[c])
        end
    end
    for (p, pkt) in enumerate(m.packets)
        if pkt.channel >= 1 && pkt.channel <= N_channels
            push!(m.chan_to_packets[pkt.channel], p)
        end
    end
    update_motif_bounds!(m)
end

function update_chan_to_motifs(motifs::Dict{Int, PurePacketMotif}, N_channels::Int)::Vector{Vector{Int}}
    chan_to_motifs = [Int[] for _ in 1:N_channels]
    for (mid, m) in motifs
        for c in 1:N_channels
            if c <= length(m.chan_to_packets) && !isempty(m.chan_to_packets[c])
                push!(chan_to_motifs[c], mid)
            end
        end
    end
    return chan_to_motifs
end

"""
    resample_occurrence_onset!(occ, m, active_mask; T_max=Inf, rng=default_rng())

Gibbs draw for occurrence onset tau_e ~ N(mu_tau, tot_prec^-1)
strictly clamped to [max(0.0, -delta_left), T_max - delta_right].
"""
function resample_occurrence_onset!(
    occ::PureOccurrence,
    m::PurePacketMotif,
    active_mask::BitVector;
    T_max::Float64=Inf,
    rng::AbstractRNG=Random.default_rng()
)
    P = length(m.packets)
    P == 0 && return

    potential = 0.0
    tot_prec = 0.0
    u = occ.u

    for p in 1:P
        c = occ.counts[p]
        c == 0 && continue
        pkt = m.packets[p]
        sig2 = pkt.var
        v_inv = c / sig2
        pred_s = 0.0
        @simd for r in 1:min(size(m.W, 1), length(u), length(active_mask))
            if active_mask[r]
                @inbounds pred_s += m.W[r, p] * u[r]
            end
        end
        tot_prec += v_inv
        potential += (v_inv / c) * (occ.sum_t[p] - c * (pkt.mu + pred_s))
    end

    if tot_prec > 0.0
        mu_tau = potential / tot_prec
        min_valid_tau = isfinite(T_max) ? max(0.0, -m.delta_left) : 0.0
        max_valid_tau = isfinite(T_max) ? max(min_valid_tau, T_max - m.delta_right) : Inf
        occ.tau = clamp(mu_tau, min_valid_tau, max_valid_tau)
    end
end

"""
    calc_marginal_log_evidence(m, counts, members, tau, u, spike_t, assign, bg_rates, active_mask; ou_ctx=nothing)

Evaluates the prior-free profile log-likelihood ratio for an occurrence at its MLE amplitude c_e.
The parameter cost for fitting (tau_e, c_e) is charged via compute_occurrence_slot_tax (ln(N_e) = 0.5 ln(N_e) + 0.5 ln(N_e)).
"""
function calc_marginal_log_evidence(
    m::PurePacketMotif,
    counts::Vector{Int},
    members::Vector{Int},
    tau::Float64,
    u::Vector{Float64},
    spike_t::Vector{Float64},
    assign::Vector{SpikeAssignment},
    bg_rates::Vector{Float64},
    active_mask::BitVector;
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing
)
    P = length(m.packets)
    P == 0 && return -Inf
    A_m = sum(p.mass for p in m.packets; init=0.0)
    N_e = sum(counts; init=0)
    (N_e == 0 || A_m <= 0.0) && return 0.0

    ratios = Float64[]
    sizehint!(ratios, length(members))
    for spk_idx in members
        p = assign[spk_idx].packet_idx
        (p <= 0 || p > P) && continue
        pkt = m.packets[p]
        sig2 = pkt.var
        sig = sqrt(sig2)
        lam0 = if ou_ctx !== nothing
            max(exp(evaluate_background_log_intensity(ou_ctx, bg_rates, pkt.channel, spike_t[spk_idx])), 1e-12)
        else
            max(bg_rates[pkt.channel], 1e-12)
        end

        pred_s = 0.0
        @simd for r in 1:min(size(m.W, 1), length(u), length(active_mask))
            if active_mask[r]
                @inbounds pred_s += m.W[r, p] * u[r]
            end
        end

        dt = spike_t[spk_idx] - (tau + pkt.mu + pred_s)
        N_i = exp(-0.5 * (dt * dt) / sig2) / (sqrt(2π) * sig)
        push!(ratios, (pkt.mass * N_i) / lam0)
    end
    isempty(ratios) && return 0.0

    c_e = clamp(Float64(length(ratios)) / A_m, 0.05, 20.0)
    for _ in 1:2
        s_w = 0.0
        @inbounds for r in ratios
            cr = c_e * r
            s_w += cr / (1.0 + cr)
        end
        c_e = max(1e-6, s_w / A_m)
    end
    llr = -c_e * A_m
    @inbounds for r in ratios
        llr += log(1.0 + c_e * r)
    end
    return llr
end

"""
    evaluate_motif_log_intensity(ctx, mid, t) -> Float64

Evaluates continuous motif engagement log-intensity y_m(t) at time t.
Returns 0.0 if ctx is nothing or if motif OU is inactive.
"""
@inline function evaluate_motif_log_intensity(
    ctx::Union{Nothing, ContinuousOUContext},
    mid::Int,
    t::Float64
)::Float64
    ctx === nothing && return 0.0
    (mid < 1 || mid > size(ctx.y_motif, 1)) && return 0.0
    dt = ctx.dt_motif
    B = ctx.B_motif
    B <= 1 && return 0.0
    idx = clamp(floor(Int, t / dt) + 1, 1, B - 1)
    alpha = (t - (idx - 1) * dt) / dt
    return (1.0 - alpha) * ctx.y_motif[mid, idx] + alpha * ctx.y_motif[mid, idx + 1]
end

"""
    compute_effective_motif_duration(ctx, mid, tau_min, tau_max) -> Float64

Calculates the exact piecewise-linear continuous exposure integral:
    T_eff,m = int_{tau_min}^{tau_max} exp(y_m(t)) dt.
Reduces identically to T_span = tau_max - tau_min when y_m(t) == 0.
"""
function compute_effective_motif_duration(
    ctx::Union{Nothing, ContinuousOUContext},
    mid::Int,
    tau_min::Float64,
    tau_max::Float64
)::Float64
    T_span = max(tau_max - tau_min, 1e-6)
    (ctx === nothing || mid < 1 || mid > size(ctx.y_motif, 1)) && return T_span
    dt = ctx.dt_motif
    B = ctx.B_motif
    B <= 1 && return T_span

    total = 0.0
    for j in 1:(B-1)
        t_lo = (j - 1) * dt
        t_hi = j * dt
        seg_lo = max(t_lo, tau_min)
        seg_hi = min(t_hi, tau_max)
        if seg_hi > seg_lo
            alpha_lo = (seg_lo - t_lo) / dt
            alpha_hi = (seg_hi - t_lo) / dt
            y_lo = (1.0 - alpha_lo) * ctx.y_motif[mid, j] + alpha_lo * ctx.y_motif[mid, j+1]
            y_hi = (1.0 - alpha_hi) * ctx.y_motif[mid, j] + alpha_hi * ctx.y_motif[mid, j+1]
            total += exp_integral_segment(y_lo, y_hi, seg_hi - seg_lo)
        end
    end
    return max(total, 0.01 * T_span)
end


"""
    prune_dead_occurrences!(occurrences, motifs, spike_t, assign, bg_rates, T_max, active_mask; ...)

Prunes occurrences using exact continuous-time RJMCMC reverse jump acceptance:
    ln R_death(e) = -Delta ln M(e) - y_m(tau_e) + ln( (beta_m + T_eff,m) * (E_m / (alpha_m + E_m - 1)) * q_birth(tau_e) )
with Campbell's theorem null-expectation normalized proposal density:
    q_birth(tau_e) = (q_sum(tau_e) + A_m) / (W_m + A_m * T_span)
evaluated on the reference background pool D_bg ∪ S_e.
Accepts death stochastically via log(rand(rng)) < min(0.0, ln_R_death).
"""
function prune_dead_occurrences!(
    occurrences::Dict{Int, PureOccurrence},
    motifs::Dict{Int, PurePacketMotif},
    spike_t::Vector{Float64},
    assign::Vector{SpikeAssignment},
    bg_rates::Vector{Float64},
    T_max::Float64,
    active_mask::BitVector;
    chan_to_spikes::Union{Nothing, Vector{Vector{Int}}}=nothing,
    counts_bg::Union{Nothing, Vector{Int}}=nothing,
    alpha_c::Float64=10.0,
    beta_c::Float64=10.0,
    alpha_m::Float64=0.05,
    beta_m::Float64=1.0,
    gamma_m::Float64=100.0,
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
    pruned_occ_deficits::Union{Nothing, Dict{Int, Float64}}=nothing,
    rng::AbstractRNG=Random.default_rng()
)
    pruned_eids = Int[]
    motif_occ_counts = Dict{Int, Int}()
    for occ in values(occurrences)
        motif_occ_counts[occ.motif] = get(motif_occ_counts, occ.motif, 0) + 1
    end

    for (eid, occ) in occurrences
        m = get(motifs, occ.motif, nothing)
        if m === nothing
            push!(pruned_eids, eid)
            continue
        end

        N_e = sum(occ.counts; init=0)
        if N_e == 0
            push!(pruned_eids, eid)
            continue
        end

        P = length(m.packets)
        tau_min = max(0.0, -m.delta_left)
        tau_max = max(tau_min, T_max - m.delta_right)
        T_span = max(tau_max - tau_min, 1e-6)
        A_m = sum(p.mass for p in m.packets; init=0.0)
        null_mass = A_m * T_span

        # 1. Evaluate Delta ln M(e) while spikes are currently assigned
        delta_ln_M = calc_marginal_log_evidence(
            m, occ.counts, occ.members, occ.tau, occ.u,
            spike_t, assign, bg_rates, active_mask;
            ou_ctx=ou_ctx
        )

        # 2. Reference state: temporarily release member spikes back to background (D_bg ∪ S_e)
        orig_assigns = [(s, assign[s]) for s in occ.members]
        for (s, a) in orig_assigns
            assign[s] = SpikeAssignment(0, 0)
            if counts_bg !== nothing && a.packet_idx > 0 && a.packet_idx <= P
                k = m.packets[a.packet_idx].channel
                if k <= length(counts_bg)
                    counts_bg[k] += 1
                end
            end
        end

        # Symmetric Scale n=1 Sequence Boundary: Occurrences must span >= 2 distinct packets
        n_active_pkts = count(c -> c > 0, occ.counts)
        if n_active_pkts < 1 || sum(occ.counts) < 2
            push!(pruned_eids, eid)
            motif_occ_counts[occ.motif] -= 1
            continue
        end

        # 3. Recompute both W_m and q_sum(tau_e) on the post-removal pool (D_bg ∪ S_e)
        W_m = 0.0
        q_sum = 0.0
        for p in 1:P
            pkt = m.packets[p]
            k = pkt.channel
            t_pred = occ.tau + pkt.mu
            lam0 = if ou_ctx !== nothing
                max(exp(evaluate_background_log_intensity(ou_ctx, bg_rates, k, t_pred)), 1e-12)
            else
                max(bg_rates[k], 1e-12)
            end
            w_p = pkt.mass / lam0
            sig2 = pkt.var
            sig = sqrt(sig2)
            inv_2sig2 = 0.5 / sig2
            norm_const = 1.0 / (sqrt(2pi) * sig)

            if chan_to_spikes !== nothing
                spks_k = chan_to_spikes[k]
                N_spks_k = length(spks_k)
                if N_spks_k > 0
                    t_lo = t_pred - 4.0 * sig
                    t_hi = t_pred + 4.0 * sig
                    i_lo = searchsortedfirst(1:N_spks_k, t_lo, lt=(idx, target) -> spike_t[spks_k[idx]] < target)
                    i_hi = searchsortedlast(1:N_spks_k, t_hi, lt=(target, idx) -> target < spike_t[spks_k[idx]])
                    @inbounds for j in i_lo:i_hi
                        s = spks_k[j]
                        if assign[s].event_id == 0
                            dt = spike_t[s] - t_pred
                            N_j = exp(-dt * dt * inv_2sig2) * norm_const
                            q_sum += w_p * N_j
                        end
                    end
                end
                N_bg_k = (counts_bg !== nothing && k <= length(counts_bg)) ? counts_bg[k] : count(s -> assign[s].event_id == 0, spks_k)
                W_m += w_p * Float64(N_bg_k)
            else
                N_bg_k = occ.counts[p]
                for (s, a) in orig_assigns
                    if a.packet_idx == p
                        dt = spike_t[s] - t_pred
                        if abs(dt) <= 4.0 * sig
                            N_j = exp(-dt * dt * inv_2sig2) * norm_const
                            q_sum += w_p * N_j
                        end
                    end
                end
                W_m += w_p * Float64(N_bg_k)
            end
        end

        denom_q = W_m + null_mass
        q_birth = (q_sum + A_m) / max(denom_q, 1e-12)

        y_m = evaluate_motif_log_intensity(ou_ctx, occ.motif, occ.tau)
        T_eff_m = compute_effective_motif_duration(ou_ctx, occ.motif, tau_min, tau_max)

        E_m = get(motif_occ_counts, occ.motif, 1)
        delta_tau = compute_motif_timing_resolution(m.packets)
        M_slots = max(Float64(E_m), T_eff_m / max(delta_tau, 1e-6))
        tax_occ = compute_occurrence_slot_tax(M_slots, max(0, E_m - 1), length(occ.members))
        ln_R_death = -delta_ln_M - y_m + tax_occ

        if ln_R_death > 0.0 && rand(rng) < (1.0 - exp(-ln_R_death))
            # Stochastic acceptance of death: keep spikes released
            push!(pruned_eids, eid)
            motif_occ_counts[occ.motif] -= 1
            if pruned_occ_deficits !== nothing
                pruned_occ_deficits[occ.motif] = max(get(pruned_occ_deficits, occ.motif, 0.0), max(0.0, ln_R_death))
            end
        else
            # Rejected death: restore original spike assignments
            for (s, orig_a) in orig_assigns
                assign[s] = orig_a
                if counts_bg !== nothing && orig_a.packet_idx > 0 && orig_a.packet_idx <= P
                    k = m.packets[orig_a.packet_idx].channel
                    if k <= length(counts_bg)
                        counts_bg[k] -= 1
                    end
                end
            end
        end
    end

    for eid in pruned_eids
        delete!(occurrences, eid)
    end

    return pruned_eids
end

# Fallback for simple tests
function prune_dead_occurrences!(
    occurrences::Dict{Int, PureOccurrence},
    motifs::Dict{Int, PurePacketMotif},
    assign::Vector{SpikeAssignment},
    bg_rates::Vector{Float64};
    min_spikes::Int=2,
    min_amplitude::Float64=0.25,
    min_evidence::Float64=0.0
)
    pruned_eids = Int[]
    for (eid, occ) in occurrences
        n_spk = sum(occ.counts; init=0)
        if n_spk < min_spikes || occ.amplitude < min_amplitude
            push!(pruned_eids, eid)
        end
    end
    for eid in pruned_eids
        occ = occurrences[eid]
        for spk_idx in occ.members
            assign[spk_idx] = SpikeAssignment(0, 0)
        end
        delete!(occurrences, eid)
    end
    return pruned_eids
end

"""
    detect_and_birth_occurrences!(occurrences, motifs, spike_t, spike_chan, chan_to_spikes, assign, bg_rates, T_max, R_max; ...)

Data-driven reversible jump MCMC birth of sequence occurrences derived from the continuous Rao score field S_m(tau).
"""
function detect_and_birth_occurrences!(
    occurrences::Dict{Int, PureOccurrence},
    motifs::Dict{Int, PurePacketMotif},
    spike_t::Vector{Float64},
    spike_chan::Vector{Int},
    chan_to_spikes::Vector{Vector{Int}},
    assign::Vector{SpikeAssignment},
    bg_rates::Vector{Float64},
    T_max::Float64,
    R_max::Int;
    alpha_c::Float64=10.0,
    beta_c::Float64=10.0,
    alpha_m::Float64=0.05,
    beta_m::Float64=1.0,
    gamma_m::Float64=100.0,
    delta_margin::Float64=3.0,
    refractory_fraction::Float64=0.5,
    delta_win::Float64=0.030,
    alpha_stopping::Float64=0.025,
    K_prop::Int=50,
    bg_times::Union{Nothing, Vector{Vector{Float64}}}=nothing,
    bg_indices::Union{Nothing, Vector{Vector{Int}}}=nothing,
    active_mask::Union{Nothing, BitVector}=nothing,
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
    pruned_occ_deficits::Union{Nothing, Dict{Int, Float64}}=nothing,
    rng::AbstractRNG=Random.default_rng()
)
    next_eid = isempty(occurrences) ? 1 : (maximum(keys(occurrences)) + 1)
    n_birthed = 0
    n_overwritten = 0
    act_mask = active_mask !== nothing ? active_mask : trues(R_max)
    curr_R = length(act_mask)
    N_channels = length(chan_to_spikes)

    for (mid, m) in motifs
        P = length(m.packets)
        P < 2 && continue
        A_m = sum(p.mass for p in m.packets; init=0.0)
        A_m <= 0.0 && continue

        tau_min = max(0.0, -m.delta_left)
        tau_max = max(tau_min, T_max - m.delta_right)
        tau_max <= tau_min && continue

        delta_tau = compute_motif_timing_resolution(m.packets)
        sigma_bar = delta_tau / sqrt(2π)
        step_tau = 0.5 * sigma_bar
        sig_max = maximum(sqrt(p.var) for p in m.packets)
        win_r = 3.5 * sig_max
        T_eff_m = compute_effective_motif_duration(ou_ctx, mid, tau_min, tau_max)
        M_slots = max(1.0, T_eff_m / max(delta_tau, 1e-6))

        mid_occs = [occ for occ in values(occurrences) if occ.motif == mid]
        sort!(mid_occs, by=occ -> occ.tau)
        mid_taus = [occ.tau for occ in mid_occs]
        E_m = length(mid_occs)

        active_chans = [c for c in 1:N_channels if !isempty(m.chan_to_packets[c]) && !isempty(chan_to_spikes[c])]
        isempty(active_chans) && continue

        # Precompute live explained rate lam_curr = lam_bg + sum_{existing occs} lam_occ on motif channels
        chan_lam = Vector{Vector{Float64}}(undef, length(active_chans))
        for (ci, c) in enumerate(active_chans)
            spks_c = chan_to_spikes[c]
            lams = Vector{Float64}(undef, length(spks_c))
            @inbounds for i in eachindex(spks_c)
                s = spks_c[i]
                lams[i] = if ou_ctx !== nothing
                    max(exp(evaluate_background_log_intensity(ou_ctx, bg_rates, c, spike_t[s])), 1e-12)
                else
                    max(bg_rates[c], 1e-12)
                end
            end
            spk_view = view(spike_t, spks_c)
            for occ in mid_occs
                for p in m.chan_to_packets[c]
                    pkt = m.packets[p]
                    sig2 = pkt.var
                    sig = sqrt(sig2)
                    pred_s = 0.0
                    @inbounds for r in 1:min(size(m.W, 1), length(occ.u), curr_R)
                        act_mask[r] && (pred_s += m.W[r, p] * occ.u[r])
                    end
                    t_pred = occ.tau + pkt.mu + pred_s
                    i_lo = searchsortedfirst(spk_view, t_pred - 4.0 * sig)
                    i_hi = searchsortedlast(spk_view, t_pred + 4.0 * sig)
                    coef = occ.amplitude * pkt.mass / (sqrt(2π) * sig)
                    @inbounds for i in i_lo:i_hi
                        dt = spike_t[spks_c[i]] - t_pred
                        lams[i] += coef * exp(-0.5 * (dt * dt) / sig2)
                    end
                end
            end
            chan_lam[ci] = lams
        end

        # Full explained rate across ALL motifs (used strictly for CUSUM step reset, not eval_tau)
        chan_lam_all = [copy(l) for l in chan_lam]
        for occ in values(occurrences)
            occ.motif == mid && continue
            haskey(motifs, occ.motif) || continue
            m_other = motifs[occ.motif]
            for (ci, c) in enumerate(active_chans)
                isempty(m_other.chan_to_packets[c]) && continue
                spks_c = chan_to_spikes[c]
                spk_view = view(spike_t, spks_c)
                lams_all = chan_lam_all[ci]
                for p_o in m_other.chan_to_packets[c]
                    pkt = m_other.packets[p_o]
                    sig2 = pkt.var
                    sig = sqrt(sig2)
                    pred_s = 0.0
                    @inbounds for r in 1:min(size(m_other.W, 1), length(occ.u), curr_R)
                        act_mask[r] && (pred_s += m_other.W[r, p_o] * occ.u[r])
                    end
                    t_pred = occ.tau + pkt.mu + pred_s
                    i_lo = searchsortedfirst(spk_view, t_pred - 4.0 * sig)
                    i_hi = searchsortedlast(spk_view, t_pred + 4.0 * sig)
                    coef = occ.amplitude * pkt.mass / (sqrt(2π) * sig)
                    @inbounds for i in i_lo:i_hi
                        dt = spike_t[spks_c[i]] - t_pred
                        lams_all[i] += coef * exp(-0.5 * (dt * dt) / sig2)
                    end
                end
            end
        end

        # Collect shifted votes tau_vote = t_s - mu_p
        vote_tau = Float64[]
        vote_spk = Int[]
        vote_ci  = Int[]
        vote_pos = Int[]
        for (ci, c) in enumerate(active_chans)
            spks_c = chan_to_spikes[c]
            for p in m.chan_to_packets[c]
                pkt = m.packets[p]
                @inbounds for i in eachindex(spks_c)
                    s = spks_c[i]
                    t_v = spike_t[s] - pkt.mu
                    (t_v < tau_min || t_v > tau_max) && continue
                    push!(vote_tau, t_v)
                    push!(vote_spk, s)
                    push!(vote_ci, ci)
                    push!(vote_pos, i)
                end
            end
        end
        length(vote_tau) < 2 && continue

        perm = sortperm(vote_tau)
        v_tau = vote_tau[perm]
        v_spk = vote_spk[perm]
        v_ci  = vote_ci[perm]
        v_pos = vote_pos[perm]
        N_votes = length(v_tau)

        # Shared multi-packet evaluator at tau_cand (O(1) stamp deduplication)
        seen_spk = Int[]
        r_buf    = Float64[]
        best_p_buf = Int[]
        seen_stamp = zeros(Int, length(spike_t))
        pkt_stamp  = zeros(Int, P)
        stamp_id   = 0

        function eval_tau(tau_cand::Float64, il::Int=0, ir::Int=-1)
            empty!(seen_spk); empty!(r_buf); empty!(best_p_buf)
            stamp_id += 1
            n_used_pkts = 0
            if il <= 0
                il = searchsortedfirst(v_tau, tau_cand - win_r)
                ir = searchsortedlast(v_tau, tau_cand + win_r)
            end
            @inbounds for idx in il:ir
                s = v_spk[idx]
                seen_stamp[s] == stamp_id && continue
                ci = v_ci[idx]
                pos = v_pos[idx]
                c = active_chans[ci]
                t_s = spike_t[s]
                lam_new = 0.0
                best_p = 0
                best_p_val = 0.0
                for p in m.chan_to_packets[c]
                    pkt = m.packets[p]
                    dt = t_s - (tau_cand + pkt.mu)
                    sig2 = pkt.var
                    abs(dt) <= 3.5 * sqrt(sig2) || continue
                    val = pkt.mass * exp(-0.5 * (dt * dt) / sig2) / (sqrt(2π) * sqrt(sig2))
                    lam_new += val
                    if val > best_p_val
                        best_p_val = val
                        best_p = p
                    end
                end
                if lam_new > 0.0
                    seen_stamp[s] = stamp_id
                    push!(seen_spk, s)
                    push!(r_buf, lam_new / chan_lam[ci][pos])
                    push!(best_p_buf, best_p)
                    if pkt_stamp[best_p] != stamp_id
                        pkt_stamp[best_p] = stamp_id
                        n_used_pkts += 1
                    end
                end
            end
            n_spk = length(r_buf)
            (n_spk < 2 || n_used_pkts < 1) && return (-Inf, 0.0, 0)
            c_e = clamp(Float64(n_spk) / A_m, 0.05, 20.0)
            for _ in 1:2
                s_w = 0.0
                @inbounds for r in r_buf
                    cr = c_e * r
                    s_w += cr / (1.0 + cr)
                end
                c_e = max(1e-6, s_w / A_m)
            end
            llr = -c_e * A_m + evaluate_motif_log_intensity(ou_ctx, mid, tau_cand)
            @inbounds for r in r_buf
                llr += log(1.0 + c_e * r)
            end
            return (llr, c_e, n_spk)
        end

        # Grid-free CUSUM scan with growth-stop reset (en < pexc) + continuous tau refinement
        min_tax = compute_occurrence_slot_tax(max(Float64(E_m + 1), M_slots), E_m, 2)
        lam_tot = sum(max(bg_rates[c], 1e-12) * length(m.chan_to_packets[c]) for c in active_chans; init=0.0)
        peaks = NamedTuple{(:llr, :tau), Tuple{Float64, Float64}}[]

        @inline function eval_cusum_excursion(a0::Int, a1::Int)
            (a1 - a0 + 1) < 2 && return
            tau_c = clamp(median(view(v_tau, a0:a1)), tau_min, tau_max)
            for _ in 1:3
                il_r = searchsortedfirst(v_tau, tau_c - win_r)
                ir_r = searchsortedlast(v_tau, tau_c + win_r)
                il_r > ir_r && break
                sw = 0.0; swt = 0.0
                @inbounds for idx in il_r:ir_r
                    c = active_chans[v_ci[idx]]
                    lam_bg = chan_lam[v_ci[idx]][v_pos[idx]]
                    t_s = spike_t[v_spk[idx]]
                    for p in m.chan_to_packets[c]
                        pkt = m.packets[p]
                        dt = (t_s - tau_c) - pkt.mu
                        abs(dt) <= 3.5 * sqrt(pkt.var) || continue
                        b = pkt.mass * exp(-0.5 * (dt * dt) / pkt.var) / (sqrt(2π) * sqrt(pkt.var))
                        w = (b / (lam_bg + b)) / pkt.var
                        sw += w; swt += w * (t_s - pkt.mu)
                    end
                end
                sw <= 1e-9 && break
                tau_c = clamp(swt / sw, tau_min, tau_max)
            end
            llr, _, _ = eval_tau(tau_c)
            if llr > min_tax
                if !isempty(peaks) && abs(tau_c - peaks[end].tau) < delta_tau
                    if llr > peaks[end].llr
                        peaks[end] = (llr=llr, tau=tau_c)
                    end
                else
                    push!(peaks, (llr=llr, tau=tau_c))
                end
            end
        end

        exc = 1.0; i0 = 1; pexc = 1.0; pi1 = 1
        @inline vote_lam(idx::Int) = max(lam_tot, Float64(P) * chan_lam_all[v_ci[idx]][v_pos[idx]])
        @inbounds for i in 2:N_votes
            eg = 0.5 * (vote_lam(i - 1) + vote_lam(i)) * (v_tau[i] - v_tau[i - 1])
            en = exc + 1.0 - eg
            if en < pexc
                eval_cusum_excursion(i0, pi1)
                exc = 1.0; i0 = i; pexc = 1.0; pi1 = i
            else
                exc = en
                if exc > pexc
                    pexc = exc; pi1 = i
                end
            end
        end
        eval_cusum_excursion(i0, pi1)

        sort!(peaks, by=pk -> pk.llr, rev=true)
        overwrite_dist = max(delta_tau, m.delta_right - m.delta_left)
        all_occs = sort!(collect(values(occurrences)), by=o -> o.tau)
        all_taus = Float64[o.tau for o in all_occs]
        m_chan_set = Set(p.channel for p in m.packets)

        for pk in peaks
            tau_star = pk.tau

            # Check existing occurrences across ALL motifs within overwrite_dist sharing channels
            incumbent_eid = 0
            min_dist = Inf
            if !isempty(all_taus)
                idx_s = searchsortedfirst(all_taus, tau_star)
                for k_range in (idx_s:length(all_taus), (idx_s - 1):-1:1)
                    for k in k_range
                        dist = abs(all_taus[k] - tau_star)
                        dist >= overwrite_dist && break
                        occ_k = all_occs[k]
                        if occ_k.motif != mid && haskey(motifs, occ_k.motif)
                            shares_chan = any(p -> p.channel in m_chan_set, motifs[occ_k.motif].packets)
                            !shares_chan && continue
                        end
                        if dist < min_dist
                            min_dist = dist
                            incumbent_eid = occ_k.id
                        end
                    end
                end
            end

            # Re-evaluate against live chan_lam (after any earlier acceptances in this sweep)
            llr_live, c_e, n_spk = eval_tau(tau_star)
            tax_occ = compute_occurrence_slot_tax(max(Float64(E_m + 1), M_slots), E_m, n_spk)
            llr_live <= tax_occ && continue

            if incumbent_eid != 0
                incumbent = occurrences[incumbent_eid]
                m_inc = get(motifs, incumbent.motif, m)
                ev_incumbent = calc_marginal_log_evidence(
                    m_inc, incumbent.counts, incumbent.members, incumbent.tau, incumbent.u,
                    spike_t, assign, bg_rates, act_mask; ou_ctx=ou_ctx
                )
                if llr_live > ev_incumbent + delta_margin
                    for j in incumbent.members
                        (1 <= j <= length(assign) && assign[j].event_id == incumbent.id) && (assign[j] = SpikeAssignment(0, 0))
                    end
                    empty!(incumbent.members)
                    incumbent.motif = mid
                    resize!(incumbent.counts, P); fill!(incumbent.counts, 0)
                    resize!(incumbent.sum_t, P); fill!(incumbent.sum_t, 0.0)
                    resize!(incumbent.sum_t2, P); fill!(incumbent.sum_t2, 0.0)
                    fill!(incumbent.u, 0.0)
                    incumbent.tau = tau_star
                    incumbent.amplitude = c_e
                    for k_idx in eachindex(seen_spk)
                        j = seen_spk[k_idx]; p = best_p_buf[k_idx]
                        assign[j] = SpikeAssignment(incumbent.id, p)
                        push!(incumbent.members, j)
                        incumbent.counts[p] += 1
                        incumbent.sum_t[p] += spike_t[j]
                        incumbent.sum_t2[p] += spike_t[j] * spike_t[j]
                    end
                    n_overwritten += 1
                    pos_inc = findfirst(o -> o.id == incumbent.id, all_occs)
                    if pos_inc !== nothing
                        deleteat!(all_occs, pos_inc); deleteat!(all_taus, pos_inc)
                        ins_pos = searchsortedfirst(all_taus, tau_star)
                        insert!(all_taus, ins_pos, tau_star); insert!(all_occs, ins_pos, incumbent)
                    end
                    continue
                elseif min_dist < delta_tau
                    continue
                end
            end

            # Birth new occurrence and add its rate onto live chan_lam
            new_occ = PureOccurrence(next_eid, mid, tau_star, curr_R, P; amplitude=c_e)
            next_eid += 1
            for k_idx in eachindex(seen_spk)
                j = seen_spk[k_idx]; p = best_p_buf[k_idx]
                assign[j] = SpikeAssignment(new_occ.id, p)
                push!(new_occ.members, j)
                new_occ.counts[p] += 1
                new_occ.sum_t[p] += spike_t[j]
                new_occ.sum_t2[p] += spike_t[j] * spike_t[j]
            end
            occurrences[new_occ.id] = new_occ
            n_birthed += 1
            E_m += 1
            ins_pos = searchsortedfirst(mid_taus, tau_star)
            insert!(mid_taus, ins_pos, tau_star)
            insert!(mid_occs, ins_pos, new_occ)

            for (ci, c) in enumerate(active_chans)
                spks_c = chan_to_spikes[c]
                spk_view = view(spike_t, spks_c)
                lams = chan_lam[ci]
                for p in m.chan_to_packets[c]
                    pkt = m.packets[p]
                    sig2 = pkt.var; sig = sqrt(sig2)
                    t_pred = tau_star + pkt.mu
                    i_lo = searchsortedfirst(spk_view, t_pred - 4.0 * sig)
                    i_hi = searchsortedlast(spk_view, t_pred + 4.0 * sig)
                    coef = c_e * pkt.mass / (sqrt(2π) * sig)
                    @inbounds for i in i_lo:i_hi
                        dt = spike_t[spks_c[i]] - t_pred
                        lams[i] += coef * exp(-0.5 * (dt * dt) / sig2)
                    end
                end
            end
        end
    end

    return (n_birthed, n_overwritten)
end

# Checkpoint backward compatibility deserializer
const MOTIF_FLOAT64_TAG = Int32(0x0e)

function Serialization.deserialize(s::Serialization.AbstractSerializer, t::Type{PurePacketMotif})
    x = ccall(:jl_new_struct_uninit, Any, (Any,), t)
    Serialization.deserialize_cycle(s, x)
    for i in 1:5
        tag = Int32(read(s.io, UInt8)::UInt8)
        if tag != Serialization.UNDEFREF_TAG
            ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), x, i-1, Serialization.handle_deserialize(s, tag))
        end
    end
    N_chans = length(x.chan_to_packets)
    x.chan_active = falses(N_chans)
    x.chan_bounds = fill((0.0, 0.0), N_chans)
    x.delta_left = 0.0
    x.delta_right = 0.0

    mark(s.io)
    if !eof(s.io)
        tag6 = Int32(read(s.io, UInt8)::UInt8)
        if tag6 == MOTIF_FLOAT64_TAG
            x.delta_left = Serialization.handle_deserialize(s, tag6)
            tag7 = Int32(read(s.io, UInt8)::UInt8)
            x.delta_right = Serialization.handle_deserialize(s, tag7)
            
            mark(s.io)
            if !eof(s.io)
                tag8 = Int32(read(s.io, UInt8)::UInt8)
                val8 = Serialization.handle_deserialize(s, tag8)
                if val8 isa BitVector && length(val8) == N_chans
                    x.chan_active = val8
                    tag9 = Int32(read(s.io, UInt8)::UInt8)
                    x.chan_bounds = Serialization.handle_deserialize(s, tag9)
                    unmark(s.io)
                    unmark(s.io)
                    return x
                else
                    reset(s.io)
                end
            end
            unmark(s.io)
            update_motif_bounds!(x)
            return x
        end
    end
    reset(s.io)
    update_motif_bounds!(x)
    return x
end
