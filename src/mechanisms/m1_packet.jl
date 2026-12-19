# mechanisms/m1_packet.jl - Level m=1 Pure Spatiotemporal Emission Packets
#
# Generative Role:
# - Unit marked point-process kernel on physical neuron c_p:
#     lambda_{m,p}(t) = a_{m,p} * N(t; tau_e + mu_p + W_{:,p}^T u_e, sigma_p^2)
# - Parameterizes emission mass a_{m,p}, canonical latency mu_p, and jitter variance var_p = sigma_p^2.
# - Governs SNR dominance radius: R_p = sigma_p * sqrt(2 * ln^+(SNR_p)).
# - Executes continuous Bayes factor bimodal split and background packet birth.

"""
    compute_packet_snr_radius(mass::Float64, var_p::Float64, bg_rate::Float64) -> Float64

Evaluates the exact physical SNR dominance radius of an emission packet:
    R_p = sigma_p * sqrt(2 * ln^+( a_{m,p} / (sqrt(2pi) * sigma_p * lambda_{0,c}) ))
where R_p == 0.0 whenever SNR_p <= 1.0 (Rule 3 SNR pruning from first principles).
"""
@inline function compute_packet_snr_radius(mass::Float64, var_p::Float64, bg_rate::Float64)::Float64
    sig = sqrt(max(var_p, 1e-8))
    lam0 = max(bg_rate, 1e-12)
    snr = mass / (sqrt(2π) * sig * lam0)
    return (snr > 1.0) ? (sig * sqrt(2.0 * log(snr))) : 0.0
end

"""
    compute_effective_bg_rate(
        chan::Int,
        mu_p::Float64,
        occurrences::Vector{PureOccurrence},
        bg_rates::Union{Nothing, Vector{Float64}},
        ou_ctx::Union{Nothing, ContinuousOUContext}
    )::Float64

Calculates the occurrence-averaged instantaneous background rate:
    lambda_bar_{0,c}^{eff}(p) = (1 / E_m) * sum_{e=1}^{E_m} lambda_c^{(0)}(tau_e + mu_p)
Ensures birth, death, and Gibbs mass sampling share the identical scalar lower truncation bound:
    a_min(p) = sqrt(2*pi) * sigma_p * lambda_bar_{0,c}^{eff}(p)
"""
function compute_effective_bg_rate(
    chan::Int,
    mu_p::Float64,
    occurrences::Vector{PureOccurrence},
    bg_rates::Union{Nothing, Vector{Float64}},
    ou_ctx::Union{Nothing, ContinuousOUContext}
)::Float64
    T_total_ou = (ou_ctx !== nothing && !isempty(ou_ctx.t_net)) ? ou_ctx.t_net[end] : 2114.29
    min_prior = 1.0 / (1.0 + T_total_ou)
    lam_static = (bg_rates !== nothing && chan <= length(bg_rates)) ? max(bg_rates[chan], min_prior) : 0.5
    if ou_ctx === nothing || isempty(occurrences)
        return lam_static
    end
    sum_lam = 0.0
    for occ in occurrences
        t_eval = occ.tau + mu_p
        sum_lam += exp(evaluate_background_log_intensity(ou_ctx, bg_rates, chan, t_eval))
    end
    return max(sum_lam / Float64(length(occurrences)), min_prior)
end

"""
    compute_channel_tax_birth(
        chan::Int,
        chan_to_packets::Vector{Vector{Int}},
        N_channels::Int;
        eta::Float64=log(2.0)
    )::Float64

Computes the combinatorial channel-dictionary Occam tax for adding a packet on `chan`:
- New channel (`k_c == 0 -> 1`): `ln((N_channels - |C_m|) / (|C_m| + 1))`
- Existing channel (`k_c >= 1 -> k_c + 1`): `eta` (geometric multiplicity cost)
"""
function compute_channel_tax_birth(
    chan::Int,
    chan_to_packets::Vector{Vector{Int}},
    N_channels::Int;
    eta::Float64=log(2.0)
)::Float64
    k_c = (chan <= length(chan_to_packets)) ? length(chan_to_packets[chan]) : 0
    active_chans = count(!isempty, chan_to_packets)

    if k_c == 0
        num = max(1, N_channels - active_chans)
        den = active_chans + 1
        return log(Float64(num) / Float64(den))
    else
        return eta
    end
end

"""
    compute_channel_tax_death(
        chan::Int,
        chan_to_packets::Vector{Vector{Int}},
        N_channels::Int;
        eta::Float64=log(2.0)
    )::Float64

Computes the exact symmetric channel Occam credit for removing a packet on `chan`:
- Removing the only packet on channel (`k_c == 1 -> 0`): `ln((N_channels - |C_m| + 1) / |C_m|)`
- Removing one of multiple packets on channel (`k_c >= 2 -> k_c - 1`): `eta`
"""
function compute_channel_tax_death(
    chan::Int,
    chan_to_packets::Vector{Vector{Int}},
    N_channels::Int;
    eta::Float64=log(2.0)
)::Float64
    k_c = (chan <= length(chan_to_packets)) ? length(chan_to_packets[chan]) : 1
    active_chans = count(!isempty, chan_to_packets)

    if k_c <= 1
        num = max(1, N_channels - active_chans + 1)
        den = max(1, active_chans)
        return log(Float64(num) / Float64(den))
    else
        return eta
    end
end

"""
    compute_motif_channel_log_prior(
        chan_to_packets::Vector{Vector{Int}},
        N_channels::Int;
        eta::Float64=log(2.0)
    )::Float64

Computes the motif-level channel log-prior:
    -ln(N_channels) - ln binom(N_channels, |C_m|) - sum_{c: k_c > 1} eta * (k_c - 1)
"""
function compute_motif_channel_log_prior(
    chan_to_packets::Vector{Vector{Int}},
    N_channels::Int;
    eta::Float64=log(2.0)
)::Float64
    active_chans = count(!isempty, chan_to_packets)
    active_chans == 0 && return 0.0

    ln_binom = loggamma(N_channels + 1) - loggamma(active_chans + 1) - loggamma(N_channels - active_chans + 1)
    ln_p = -log(Float64(max(1, N_channels))) - ln_binom
    for c in 1:length(chan_to_packets)
        k_c = length(chan_to_packets[c])
        if k_c > 1
            ln_p -= eta * Float64(k_c - 1)
        end
    end
    return ln_p
end

"""
    compute_motif_timing_resolution(packets::Vector{Packet}; sigma_prior::Float64=0.015)::Float64

Precision-weighted effective timing slot width `Delta_tau = sqrt(2*pi) * sigma_bar_m`,
where `sigma_bar_m = sqrt(sum(a_p) / sum(a_p / var_p))`.
"""
function compute_motif_timing_resolution(
    packets::Vector{Packet};
    sigma_prior::Float64=0.015
)::Float64
    isempty(packets) && return sqrt(2π) * sigma_prior
    sum_a = 0.0
    sum_prec = 0.0
    for pkt in packets
        a_p = max(pkt.mass, 1e-6)
        v_p = max(pkt.var, 1e-8)
        sum_a += a_p
        sum_prec += a_p / v_p
    end
    sigma_bar = (sum_prec > 0.0) ? sqrt(sum_a / sum_prec) : sigma_prior
    return sqrt(2π) * max(sigma_bar, 1e-4)
end

"""
    compute_occurrence_slot_tax(M_slots::Float64, E_curr::Int, N_e::Int)::Float64

Incremental volume-binomial occurrence cost for `E_curr -> E_curr + 1`:
    ln((M_slots - E_curr) / (E_curr + 1)) + 0.5 * ln(max(1, N_e))
"""
@inline function compute_occurrence_slot_tax(M_slots::Float64, E_curr::Int, N_e::Int)::Float64
    rem_slots = max(1.0, M_slots - Float64(E_curr))
    return log(rem_slots / Float64(max(1, E_curr + 1))) + log(Float64(max(1, N_e)))
end

"""
    compute_motif_occurrences_tax(M_slots::Float64, E_m::Int, occ_spike_counts)::Float64

Motif-level volume-binomial occurrence cost for `E_m` occurrences in `M_slots` slots:
    ln(M_slots) + ln binom(M_slots, E_m) + sum_e ln(max(1, N_e))
"""
function compute_motif_occurrences_tax(M_slots::Float64, E_m::Int, occ_spike_counts)::Float64
    E_m <= 0 && return 0.0
    M_eff = max(Float64(E_m), M_slots)
    ln_n_occ = log(M_eff)
    ln_binom = loggamma(M_eff + 1.0) - loggamma(Float64(E_m) + 1.0) - loggamma(M_eff - Float64(E_m) + 1.0)
    ln_cont = 0.0
    for n_e in occ_spike_counts
        ln_cont += log(Float64(max(1, n_e)))
    end
    return ln_n_occ + ln_binom + ln_cont
end

"""
    compute_motif_mu_center(packets::Vector{Packet})::Float64

Mass-weighted mean latency of a motif's packets (falls back to unweighted mean or 0.0).
"""
function compute_motif_mu_center(packets::Vector{Packet})::Float64
    isempty(packets) && return 0.0
    w_sum = 0.0
    m_sum = 0.0
    for p in packets
        w = max(p.mass, 0.0)
        w_sum += w
        m_sum += w * p.mu
    end
    return w_sum > 0.0 ? (m_sum / w_sum) : mean(p.mu for p in packets)
end

"""
    compute_packet_continuous_and_gap_tax(mu_p, sig_p, mu_bar, n_spikes; eta=log(2.0))::Float64

Unified per-packet Occam penalty:
- 1.5 * ln(max(1, n_spikes)): 3-parameter Laplace/BIC cost for (mu_p, a_p, sigma_p^2)
- eta * |mu_p - mu_bar| / (sqrt(2pi) * sig_p): geometric survival cost across skipped width slots
"""
@inline function compute_same_channel_interference(
    mu_p::Float64,
    sig_p::Float64,
    chan::Int,
    packets::Vector{Packet},
    chan_to_packets::Vector{Vector{Int}};
    exclude_pkt_id::Int=0
)::Tuple{Float64, Float64}
    (chan < 1 || chan > length(chan_to_packets)) && return (0.0, 0.0)
    var_p = max(sig_p * sig_p, 1e-8)
    extra_rate = 0.0
    overlap_sum = 0.0
    @inbounds for q in chan_to_packets[chan]
        q == exclude_pkt_id && continue
        pkt_q = packets[q]
        var_q = max(pkt_q.var, 1e-8)
        dt = mu_p - pkt_q.mu
        dt2 = dt * dt
        extra_rate += max(pkt_q.mass, 0.0) * exp(-0.5 * dt2 / var_q) / sqrt(2π * var_q)
        overlap_sum += exp(-0.5 * dt2 / (var_p + var_q))
    end
    return (extra_rate, overlap_sum)
end

function compute_packet_continuous_and_gap_tax(
    mu_p::Float64,
    sig_p::Float64,
    mu_bar::Float64,
    n_spikes::Int;
    eta::Float64=log(2.0),
    E_occ::Float64=0.0,
    occ_density::Float64=0.0,
    bg_rate::Float64=-1.0,
    a_p::Float64=1.0,
    extra_rate::Float64=0.0,
    overlap_sum::Float64=0.0
)::Float64
    laplace_3p = if E_occ > 0.0
        0.5 * log(Float64(max(1, n_spikes))) + log(max(E_occ, 1.0))
    else
        1.5 * log(Float64(max(1, n_spikes)))
    end
    slot_w = sqrt(2π) * max(sig_p, 1e-6)
    eta_eff = if bg_rate >= 0.0
        mu_bg = (max(bg_rate, 1e-12) + max(extra_rate, 0.0)) * slot_w
        log1p(mu_bg / max(a_p, 1e-6))
    else
        eta
    end
    gap = abs(mu_p - mu_bar)
    k_slots = gap / slot_w
    E_amb = E_occ > 0.0 ? E_occ : 1.0
    return laplace_3p + eta_eff * k_slots + log1p(max(0.0, occ_density) * gap + E_amb * max(0.0, overlap_sum))
end

"""
    sample_packet_masses!(m::PurePacketMotif, occurrences::Vector{PureOccurrence}; ...)

Updates packet emission masses a_{m,p} to their empirical MLE (sum_e c_{e,p} / sum_e c_e).
"""
function sample_packet_masses!(
    m::PurePacketMotif,
    occurrences::Vector{PureOccurrence};
    alpha_a::Float64=1.0,
    beta_a::Float64=1.0,
    bg_rates::Union{Nothing, Vector{Float64}}=nothing,
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
    channels::Union{Nothing, AbstractVector{Int}}=nothing,
    rng::AbstractRNG=Random.default_rng()
)
    P = length(m.packets)
    P == 0 && return

    E_tilde = sum(occ.amplitude for occ in occurrences; init=0.0)
    if channels === nothing && !isempty(occurrences) && E_tilde > 1e-8
        mean_c = E_tilde / Float64(length(occurrences))
        @inbounds for occ in occurrences
            occ.amplitude /= mean_c
        end
        E_tilde = Float64(length(occurrences))
    end

    for p in 1:P
        pkt = m.packets[p]
        chan = pkt.channel
        if channels !== nothing && !(chan in channels)
            continue
        end
        c_tot = sum(occ.counts[p] for occ in occurrences; init=0)
        pkt.mass = (c_tot > 0) ? (Float64(c_tot) / max(E_tilde, 1e-4)) : 0.0
    end
end

"""
    update_packet_corridors!(m::PurePacketMotif, occurrences::Vector{PureOccurrence}, active_mask::BitVector; anchor_origin=true, damp=0.2, nu_0=10.0, S_0=0.00025)

Updates packet canonical latencies mu_p and jitter variances var_p with origin anchoring mu_1 == 0.
Returns the origin_offset shift absorbed by occurrences.
"""
function update_packet_corridors!(
    m::PurePacketMotif,
    occurrences::Vector{PureOccurrence},
    active_mask::BitVector;
    anchor_origin::Bool=true,
    damp::Float64=0.2,
    nu_0::Float64=10.0,
    S_0::Float64=0.00025,
    channels::Union{Nothing, AbstractVector{Int}}=nothing
)
    P = length(m.packets)
    P == 0 && return 0.0
    E = length(occurrences)

    mu_bar_all = compute_motif_mu_center(m.packets)
    tau_ref_sq = 0.003^2

    for p in 1:P
        pkt = m.packets[p]
        chan = pkt.channel
        if channels !== nothing && !(chan in channels)
            continue
        end
        tot_c = 0
        weighted_delta = 0.0
        sum_sq_err = 0.0

        for occ in occurrences
            c = occ.counts[p]
            c == 0 && continue
            u = occ.u
            pred_s = 0.0
            for r in 1:min(length(active_mask), length(u), size(m.W, 1))
                if active_mask[r]
                    pred_s += m.W[r, p] * u[r]
                end
            end
            mean_t = occ.sum_t[p] / c
            target_t = occ.tau + pkt.mu + pred_s
            weighted_delta += (mean_t - target_t) * c
            tot_c += c
            sq_err = occ.sum_t2[p] - 2.0 * target_t * occ.sum_t[p] + c * target_t * target_t
            sum_sq_err += max(0.0, sq_err)
        end

        if tot_c > 0
            mean_offset = pkt.mu + (weighted_delta / tot_c)
            sig_curr = sqrt(max(pkt.var, tau_ref_sq))
            shrink = (log(2.0) * sig_curr) / (sqrt(2π) * Float64(tot_c))
            diff_center = mean_offset - mu_bar_all
            mu_target = abs(diff_center) <= shrink ? mu_bar_all : (mean_offset - sign(diff_center) * shrink)
            pkt.mu += damp * (mu_target - pkt.mu)

            g = log(2.0) * abs(pkt.mu - mu_bar_all) / sqrt(2π)
            sig_new = (g + sqrt(g * g + 4.0 * Float64(tot_c) * sum_sq_err)) / (2.0 * Float64(tot_c))
            pkt.var = max(sig_new * sig_new, tau_ref_sq)
        end
    end

    origin_offset = 0.0
    if anchor_origin && P > 0 && channels === nothing
        origin_offset = m.packets[1].mu
        if origin_offset != 0.0
            for p in 1:P
                m.packets[p].mu -= origin_offset
            end
            for occ in occurrences
                occ.tau += origin_offset
            end
        end
    end

    return origin_offset
end

"""
    prune_dead_packets!(
        m::PurePacketMotif,
        occurrences::Vector{PureOccurrence},
        bg_rates::Vector{Float64},
        N_channels::Int;
        spike_t::Union{Nothing, Vector{Float64}}=nothing,
        spike_chan::Union{Nothing, Vector{Int}}=nothing,
        assign::Union{Nothing, Vector{SpikeAssignment}}=nothing,
        ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
        active_mask::Union{Nothing, BitVector}=nothing,
        ard_alphas::Union{Nothing, Vector{Float64}}=nothing,
        sigma_prior::Float64=0.015,
        alpha_a::Float64=1.0,
        beta_a::Float64=1.0,
        counts_bg::Union{Nothing, Vector{Int}}=nothing,
        rng::AbstractRNG=Random.default_rng(),
        occam_tax::Float64=2.0
    )::Vector{Int}

Prunes packets using the exact symmetric Metropolis-Hastings reverse-jump (P -> P-1):
1. Last-packet protection: P_m <= 1 is never deleted.
2. Single-step reversibility: Rejects death proposal (alpha_death = 0) if mu_p lies outside the survivor envelope reach.
3. Evaluates analytical Gamma-marginalized log-evidence Delta ln M_p using instantaneous adapted background null lambda_c^{(0)}(t_s).
4. Evaluates continuous parameter Occam volume tax on the survivor envelope S_m(P_m \\ {p}).
5. Accepts/rejects death jump via Metropolis-Hastings detailed balance ratio.
"""
function prune_dead_packets!(
    m::PurePacketMotif,
    occurrences::Vector{PureOccurrence},
    bg_rates::Vector{Float64},
    N_channels::Int;
    spike_t::Union{Nothing, Vector{Float64}}=nothing,
    spike_chan::Union{Nothing, Vector{Int}}=nothing,
    assign::Union{Nothing, Vector{SpikeAssignment}}=nothing,
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
    active_mask::Union{Nothing, BitVector}=nothing,
    ard_alphas::Union{Nothing, Vector{Float64}}=nothing,
    sigma_prior::Float64=0.015,
    alpha_a::Float64=1.0,
    beta_a::Float64=1.0,
    counts_bg::Union{Nothing, Vector{Int}}=nothing,
    channels::Union{Nothing, AbstractVector{Int}}=nothing,
    delta_reach_kw::Union{Nothing, Float64}=nothing,
    occ_density::Float64=0.0,
    rng::AbstractRNG=Random.default_rng(),
    occam_tax::Float64=2.0
)::Vector{Int}
    P = length(m.packets)
    (channels === nothing && P <= 1) && return Int[]
    E_m = length(occurrences)
    E_eff = max(sum(occ.amplitude for occ in occurrences; init=0.0), 1.0)
    var_prior = sigma_prior^2
    N_ch_eff = (channels === nothing) ? N_channels : length(channels)

    dead_packets = Int[]

    for p in 1:P
        if channels === nothing && P - length(dead_packets) <= 2
            break
        end
        pkt = m.packets[p]
        chan = pkt.channel
        if channels !== nothing && !(chan in channels)
            continue
        end
        survivors_tentative = [q for q in 1:P if q != p]
        isempty(survivors_tentative) && continue

        # 1. Physical Survivor Support Envelope: S_m(P_m \ {p})
        min_surv_mu = minimum(m.packets[q].mu for q in survivors_tentative)
        max_surv_mu = maximum(m.packets[q].mu for q in survivors_tentative)
        surv_left = minimum(m.packets[q].mu - 4.0 * sqrt(m.packets[q].var) for q in survivors_tentative)
        surv_right = maximum(m.packets[q].mu + 4.0 * sqrt(m.packets[q].var) for q in survivors_tentative)
        proposal_support = max(surv_right - surv_left, 6.0 * sigma_prior)

        curr_left = minimum(m.packets[q].mu - 4.0 * sqrt(m.packets[q].var) for q in 1:P)
        curr_right = maximum(m.packets[q].mu + 4.0 * sqrt(m.packets[q].var) for q in 1:P)
        proposal_support_curr = max(curr_right - curr_left, 6.0 * sigma_prior)

        # 2. Single-Step Reversibility Guard:
        # If mu_p is outside surv_left..surv_right enlarged by search reach delta_reach,
        # a single birth proposal on the survivors could never reach mu_p.
        delta_reach = (delta_reach_kw !== nothing) ? delta_reach_kw : max(3.0 * sigma_prior, 0.25)
        search_left = surv_left - delta_reach
        search_right = surv_right + delta_reach
        is_extremal = (pkt.mu < min_surv_mu) || (pkt.mu > max_surv_mu)
        if is_extremal && (pkt.mu < search_left || pkt.mu > search_right)
            continue
        end

        isempty(occurrences) && return Int[]

        # 3. Continuous Parameter Occam Volume Tax on Survivor Support with Contraction Bonus and Channel Prior
        tax_loadings = 0.0
        if active_mask !== nothing && ard_alphas !== nothing
            for r in 1:min(length(active_mask), length(ard_alphas))
                if active_mask[r]
                    alpha_r = ard_alphas[r]
                    tax_loadings += 0.5 * log(1.0 + E_eff / (max(alpha_r, 1.0) * var_prior))
                end
            end
        end

        tax_chan = compute_channel_tax_death(chan, m.chan_to_packets, N_ch_eff)
        mu_bar_m = compute_motif_mu_center(m.packets)
        c_tot = sum(occ.counts[p] for occ in occurrences; init=0)
        bg_r_p = (chan <= length(bg_rates)) ? bg_rates[chan] : 0.5
        sig_p_val = sqrt(pkt.var)
        ex_rate_p, ov_sum_p = compute_same_channel_interference(pkt.mu, sig_p_val, chan, m.packets, m.chan_to_packets; exclude_pkt_id=pkt.id)
        tax_occam = compute_packet_continuous_and_gap_tax(pkt.mu, sig_p_val, mu_bar_m, c_tot; E_occ=E_eff, occ_density=occ_density, bg_rate=bg_r_p, a_p=pkt.mass, extra_rate=ex_rate_p, overlap_sum=ov_sum_p) + tax_loadings + tax_chan

        # 4. Evaluate Gamma-Marginalized Log-Evidence Delta ln M_p
        llr_p = 0.0

        if spike_t !== nothing && assign !== nothing && c_tot > 0
            cand_dt = Float64[]
            cand_lam = Float64[]
            var_p = max(pkt.var, 1e-8)
            sigma_p = sqrt(var_p)
            delta_win = 3.5 * sigma_p

            for occ in occurrences
                u = occ.u
                pred_s = 0.0
                if active_mask !== nothing
                    for r in 1:min(length(active_mask), length(u), size(m.W, 1))
                        if active_mask[r]
                            pred_s += m.W[r, p] * u[r]
                        end
                    end
                end
                t_pred = occ.tau + pkt.mu + pred_s
                i_lo = searchsortedfirst(spike_t, t_pred - delta_win)
                i_hi = searchsortedlast(spike_t, t_pred + delta_win)
                @inbounds for s_idx in i_lo:i_hi
                    (spike_chan !== nothing && spike_chan[s_idx] != chan) && continue
                    as = assign[s_idx]
                    (as.event_id == 0 || as.event_id == occ.id) || continue
                    t_s = spike_t[s_idx]
                    dt = t_s - t_pred
                    lam_bg = if ou_ctx !== nothing
                        exp(evaluate_background_log_intensity(ou_ctx, bg_rates, chan, t_s))
                    else
                        (chan <= length(bg_rates)) ? max(bg_rates[chan], 1e-12) : 0.5
                    end
                    lam_other = compute_channel_explained_rate(m, occ, chan, t_s, lam_bg, active_mask; exclude_p=p)
                    push!(cand_dt, dt)
                    push!(cand_lam, lam_other)
                end
            end

            a_post = (pkt.mass > 0.0) ? pkt.mass : (Float64(c_tot) / E_eff)
            for _ in 1:2
                sw_resp = 0.0
                nc = a_post / (sqrt(2π) * sigma_p)
                @inbounds for (dt, lam_s) in zip(cand_dt, cand_lam)
                    b = nc * exp(-0.5 * (dt * dt) / var_p)
                    sw_resp += b / (lam_s + b)
                end
                a_post = sw_resp / E_eff
            end
            nc_final = a_post / (sqrt(2π) * sigma_p)
            @inbounds for (dt, lam_s) in zip(cand_dt, cand_lam)
                bump = nc_final * exp(-0.5 * (dt * dt) / var_p)
                llr_p += log(1.0 + bump / lam_s)
            end
            llr_p -= E_eff * a_post
        else
            # Analytical fallback for unit tests without full spike arrays
            sigma_p = sqrt(pkt.var)
            lam0 = compute_effective_bg_rate(chan, pkt.mu, occurrences, bg_rates, ou_ctx)
            a_post = Float64(c_tot) / E_eff
            bump = a_post / (sqrt(2π) * sigma_p)
            llr_p = Float64(c_tot) * log(1.0 + bump / lam0) - E_eff * a_post
            if c_tot == 0 || (c_tot < 2 && (a_post / (sqrt(2π) * sigma_p * lam0)) <= 1.0)
                llr_p = -Inf
            end
        end

        # 5. Soft stochastic death only when net evidence favors removing (delta_post < 0)
        delta_post = llr_p - tax_occam
        ln_R_death = -delta_post

        if ln_R_death > 0.0 && rand(rng) < (1.0 - exp(-ln_R_death))
            push!(dead_packets, p)
        end
    end

    isempty(dead_packets) && return dead_packets

    # Anchor Handover if Packet 1 pruned
    if 1 in dead_packets
        first_survivor = 0
        for p in 1:P
            if !(p in dead_packets)
                first_survivor = p
                break
            end
        end
        if first_survivor > 0
            handover_shift = m.packets[first_survivor].mu
            for p in 1:P
                m.packets[p].mu -= handover_shift
            end
            for occ in occurrences
                occ.tau += handover_shift
            end
        end
    end

    survivors = [p for p in 1:P if !(p in dead_packets)]
    if isempty(survivors)
        survivors = [argmax([pkt.mass for pkt in m.packets])]
    end

    P_new = length(survivors)
    new_packets = Vector{Packet}(undef, P_new)
    new_W = zeros(Float64, size(m.W, 1), P_new)

    for (new_p, old_p) in enumerate(survivors)
        pkt = m.packets[old_p]
        pkt.id = new_p
        new_packets[new_p] = pkt
        new_W[:, new_p] = m.W[:, old_p]
    end

    m.packets = new_packets
    m.W = new_W
    rebuild_inverted_index!(m, N_channels)

    old_to_new = zeros(Int, P)
    for (new_p, old_p) in enumerate(survivors)
        old_to_new[old_p] = new_p
    end

    if assign !== nothing
        occ_id_set = Set(occ.id for occ in occurrences)
        dead_set = Set(dead_packets)
        @inbounds for s_idx in eachindex(assign)
            as = assign[s_idx]
            if as.event_id > 0 && (as.event_id in occ_id_set)
                old_p = as.packet_idx
                if old_p in dead_set
                    assign[s_idx] = SpikeAssignment(0, 0)
                elseif 1 <= old_p <= P
                    assign[s_idx] = SpikeAssignment(as.event_id, old_to_new[old_p])
                end
            end
        end
        for occ in occurrences
            filter!(s_idx -> (1 <= s_idx <= length(assign)) && assign[s_idx].event_id == occ.id, occ.members)
        end
    end

    for occ in occurrences
        new_counts = zeros(Int, P_new)
        new_sum_t = zeros(Float64, P_new)
        new_sum_t2 = zeros(Float64, P_new)
        for (new_p, old_p) in enumerate(survivors)
            if old_p <= length(occ.counts)
                new_counts[new_p] = occ.counts[old_p]
                new_sum_t[new_p] = occ.sum_t[old_p]
                new_sum_t2[new_p] = occ.sum_t2[old_p]
            end
        end
        occ.counts = new_counts
        occ.sum_t = new_sum_t
        occ.sum_t2 = new_sum_t2
    end

    update_motif_bounds!(m; bg_rates=bg_rates)
    return dead_packets
end

"""
    CandidateBirth

Pre-allocated carrier for deterministic candidate evaluation across threads.
"""
struct CandidateBirth
    valid::Bool
    chan::Int
    best_llr::Float64
    mu_refined::Float64
    occam_birth::Float64
    n_spikes::Int
    a_cand::Float64
    sig_refined::Float64
end
CandidateBirth(valid::Bool, chan::Int, best_llr::Float64, mu_refined::Float64, occam_birth::Float64) = CandidateBirth(valid, chan, best_llr, mu_refined, occam_birth, 0, 0.0, 0.0)
CandidateBirth(valid::Bool, chan::Int, best_llr::Float64, mu_refined::Float64, occam_birth::Float64, n_spikes::Int) = CandidateBirth(valid, chan, best_llr, mu_refined, occam_birth, n_spikes, 0.0, 0.0)

@inline function compute_channel_explained_rate(
    m::PurePacketMotif,
    occ::PureOccurrence,
    chan::Int,
    t_s::Float64,
    lam_bg::Float64,
    active_mask::Union{Nothing, BitVector};
    exclude_p::Int=0
)::Float64
    lam_tot = lam_bg
    for q in m.chan_to_packets[chan]
        q == exclude_p && continue
        pkt = m.packets[q]
        pred_s = 0.0
        if active_mask !== nothing
            @inbounds for r in 1:min(length(active_mask), length(occ.u))
                if active_mask[r] && r <= size(m.W, 1)
                    pred_s += m.W[r, q] * occ.u[r]
                end
            end
        end
        dt_q = t_s - (occ.tau + pkt.mu + pred_s)
        if abs(dt_q) <= 4.0 * sqrt(pkt.var)
            lam_tot += occ.amplitude * pkt.mass * exp(-0.5 * (dt_q * dt_q) / pkt.var) / sqrt(2π * pkt.var)
        end
    end
    return lam_tot
end

"""
    cusum_fit_top_packet(rel_t, lam_curr, E_eff, mu_bar, tau_ref; existing_mus, use_gap, s_left, s_right)

Scan sorted relative spike times `rel_t` against `lam_curr` via 1D CUSUM, refine the top
excursion with 3 steps of responsibility-weighted EM, and return
`(valid, mu_ref, sig_ref, a_ref, llr, n_win)`.
"""
function cusum_fit_top_packet(
    rel_t::Vector{Float64},
    lam_curr::Vector{Float64},
    E_eff::Float64,
    mu_bar::Float64,
    tau_ref::Float64;
    existing_mus::Vector{Float64}=Float64[],
    use_gap::Bool=true,
    s_left::Float64=-Inf,
    s_right::Float64=Inf
)
    N = length(rel_t)
    N < 2 && return (false, 0.0, 0.0, 0.0, -Inf, 0)

    best_score = -Inf
    best_ex = (i0=1, i1=1, exc=0.0, mu0=0.0, sig0=tau_ref)
    exc = 1.0; nbg = 0.0; i0 = 1; pexc = 1.0; pi1 = 1; pnbg = 0.0

    @inline function check_ex(a0, a1, pe, pb)
        (a1 - a0 + 1) < 2 && return
        sub = view(rel_t, a0:a1)
        mu0 = median(sub)
        (mu0 < s_left || mu0 > s_right) && return
        mad = 1.4826 * median(abs.(sub .- mu0))
        sig0 = max(tau_ref, mad > 0.0 ? mad : std(sub))
        z = pe / sqrt(max(1.0, pb))
        sc = 0.5 * z * z - (use_gap ? log(2.0) * abs(mu0 - mu_bar) / (sqrt(2π) * sig0) : 0.0)
        if sc > best_score
            best_score = sc
            best_ex = (i0=a0, i1=a1, exc=pe, mu0=mu0, sig0=sig0)
        end
    end

    @inbounds for i in 2:N
        eg = E_eff * 0.5 * (lam_curr[i - 1] + lam_curr[i]) * (rel_t[i] - rel_t[i - 1])
        en = exc + 1.0 - eg
        if en <= 0.0
            check_ex(i0, pi1, pexc, pnbg)
            exc = 1.0; nbg = 0.0; i0 = i; pexc = 1.0; pi1 = i; pnbg = 0.0
        else
            exc = en; nbg += eg
            if exc > pexc
                pexc = exc; pi1 = i; pnbg = nbg
            end
        end
    end
    check_ex(i0, pi1, pexc, pnbg)
    best_score <= 0.0 && return (false, 0.0, 0.0, 0.0, -Inf, 0)

    mu_ref = clamp(best_ex.mu0, s_left, s_right)
    sig_ref = best_ex.sig0
    var_ref = sig_ref * sig_ref
    a_ref = max(1e-4, best_ex.exc / E_eff)

    for _ in 1:3
        win_r = 3.5 * sig_ref
        il = searchsortedfirst(rel_t, mu_ref - win_r)
        ir = searchsortedlast(rel_t, mu_ref + win_r)
        sw = 0.0; swt = 0.0
        nc = a_ref / (sqrt(2π) * sig_ref)
        @inbounds for j in il:ir
            dt = rel_t[j] - mu_ref
            b = nc * exp(-0.5 * (dt * dt) / var_ref)
            w = b / (lam_curr[j] + b)
            sw += w; swt += w * rel_t[j]
        end
        sw <= 1e-6 && break
        a_ref = sw / E_eff
        mt = swt / sw
        if use_gap
            shrink = (log(2.0) * sig_ref) / (sqrt(2π) * sw)
            dc = mt - mu_bar
            mu_ref = clamp(abs(dc) <= shrink ? mu_bar : (mt - sign(dc) * shrink), s_left, s_right)
        else
            mu_ref = clamp(mt, s_left, s_right)
        end

        Sw = 0.0
        nc = a_ref / (sqrt(2π) * sig_ref)
        @inbounds for j in il:ir
            dt = rel_t[j] - mu_ref
            b = nc * exp(-0.5 * (dt * dt) / var_ref)
            Sw += (b / (lam_curr[j] + b)) * (dt * dt)
        end
        gg = use_gap ? (log(2.0) * abs(mu_ref - mu_bar) / sqrt(2π)) : 0.0
        sig_ref = max(tau_ref, (gg + sqrt(gg * gg + 4.0 * sw * Sw)) / (2.0 * sw))
        var_ref = sig_ref * sig_ref
    end

    for m0 in existing_mus
        abs(mu_ref - m0) < tau_ref && return (false, 0.0, 0.0, 0.0, -Inf, 0)
    end

    win_final = 3.5 * sig_ref
    idx_left = searchsortedfirst(rel_t, mu_ref - win_final)
    idx_right = searchsortedlast(rel_t, mu_ref + win_final)
    llr = -E_eff * a_ref
    nc = a_ref / (sqrt(2π) * sig_ref)
    @inbounds for j in idx_left:idx_right
        dt = rel_t[j] - mu_ref
        llr += log(1.0 + nc * exp(-0.5 * (dt * dt) / var_ref) / lam_curr[j])
    end
    n_win = max(1, idx_right - idx_left + 1)
    return (a_ref > 0.0 && llr > 0.0, mu_ref, sig_ref, a_ref, llr, n_win)
end

"""
    cusum_scan_excursions(t_vec, lam_vec, tau_ref; extra_tax=0.0, base_cost=1.0)

Scan a sorted single-channel spike stream `t_vec` via CUSUM with growth-stop reset
(`en < pexc`) and `0.5 * z^2 > 2.0` prefilter, returning all excursions with positive net LLR.
"""
function cusum_scan_excursions(
    t_vec::Vector{Float64},
    lam_vec::Vector{Float64},
    tau_ref::Float64;
    extra_tax::Float64=0.0,
    base_cost::Float64=1.0,
    propose_only::Bool=false
)
    N = length(t_vec)
    out = @NamedTuple{t0::Float64, t_start::Float64, t_end::Float64, mu::Float64, sig::Float64, a::Float64, llr::Float64, nw::Int, net::Float64}[]
    N < 2 && return out

    raw_ex = @NamedTuple{i0::Int, i1::Int, exc::Float64, mu0::Float64, sig0::Float64, sc::Float64}[]
    exc = 1.0; nbg = 0.0; i0 = 1; pexc = 1.0; pi1 = 1; pnbg = 0.0

    @inline function push_ex(a0, a1, pe, pb)
        (a1 - a0 + 1) < 2 && return
        z = pe / sqrt(max(1.0, pb))
        sc = 0.5 * z * z
        sc <= 2.0 && return
        sub = view(t_vec, a0:a1)
        mu0 = median(sub)
        mad = 1.4826 * median(abs.(sub .- mu0))
        sig0 = max(tau_ref, mad > 0.0 ? mad : std(sub))
        push!(raw_ex, (i0=a0, i1=a1, exc=pe, mu0=mu0, sig0=sig0, sc=sc))
    end

    @inbounds for i in 2:N
        eg = 0.5 * (lam_vec[i - 1] + lam_vec[i]) * (t_vec[i] - t_vec[i - 1])
        en = exc + 1.0 - eg
        if en < pexc
            push_ex(i0, pi1, pexc, pnbg)
            exc = 1.0; nbg = 0.0; i0 = i; pexc = 1.0; pi1 = i; pnbg = 0.0
        else
            exc = en; nbg += eg
            if exc > pexc
                pexc = exc; pi1 = i; pnbg = nbg
            end
        end
    end
    push_ex(i0, pi1, pexc, pnbg)

    if propose_only
        for ex in raw_ex
            push!(out, (t0=ex.mu0, t_start=t_vec[ex.i0], t_end=t_vec[ex.i1], mu=ex.mu0, sig=ex.sig0, a=ex.exc, llr=ex.sc, nw=ex.i1 - ex.i0 + 1, net=ex.sc))
        end
        return out
    end

    for ex in raw_ex
        mu_ref = ex.mu0; sig_ref = ex.sig0; var_ref = sig_ref * sig_ref; a_ref = max(1e-4, ex.exc)
        for _ in 1:3
            win_r = 3.5 * sig_ref
            il = searchsortedfirst(t_vec, mu_ref - win_r)
            ir = searchsortedlast(t_vec, mu_ref + win_r)
            sw = 0.0; swt = 0.0
            nc = a_ref / (sqrt(2π) * sig_ref)
            @inbounds for j in il:ir
                dt = t_vec[j] - mu_ref
                b = nc * exp(-0.5 * (dt * dt) / var_ref)
                w = b / (lam_vec[j] + b)
                sw += w; swt += w * t_vec[j]
            end
            sw <= 1e-6 && break
            a_ref = sw; mu_ref = swt / sw
            Sw = 0.0; nc = a_ref / (sqrt(2π) * sig_ref)
            @inbounds for j in il:ir
                dt = t_vec[j] - mu_ref
                b = nc * exp(-0.5 * (dt * dt) / var_ref)
                Sw += (b / (lam_vec[j] + b)) * (dt * dt)
            end
            sig_ref = max(tau_ref, sqrt(Sw / sw))
            var_ref = sig_ref * sig_ref
        end
        win_r = 3.5 * sig_ref
        il = searchsortedfirst(t_vec, mu_ref - win_r)
        ir = searchsortedlast(t_vec, mu_ref + win_r)
        llr = -a_ref
        nc = a_ref / (sqrt(2π) * sig_ref)
        @inbounds for j in il:ir
            dt = t_vec[j] - mu_ref
            llr += log(1.0 + nc * exp(-0.5 * (dt * dt) / var_ref) / lam_vec[j])
        end
        nw = max(1, ir - il + 1)
        net = llr - (base_cost + 1.5 * log(Float64(nw)) + extra_tax)
        net > 0.0 && push!(out, (t0=mu_ref, t_start=min(t_vec[ex.i0], t_vec[il]), t_end=max(t_vec[ex.i1], t_vec[ir]), mu=mu_ref, sig=sig_ref, a=a_ref, llr=llr, nw=nw, net=net))
    end
    return out
end

"""
    detect_and_birth_packets!(m::PurePacketMotif, occurrences, spike_t, spike_chan, assign, bg_rates, N_channels; ...)

Unified RJMCMC packet birth scan: evaluates both unassigned background spikes and spikes
within this motif's occurrences against the full additive explained intensity
`lambda_bg + sum_{q in chan} lambda_{occ, q}(t_s)` (assignment-independent).
"""
function detect_and_birth_packets!(
    m::PurePacketMotif,
    occurrences::Vector{PureOccurrence},
    spike_t::Vector{Float64},
    spike_chan::Vector{Int},
    assign::Vector{SpikeAssignment},
    bg_rates::Vector{Float64},
    N_channels::Int;
    chan_spikes::Union{Nothing, Vector{Vector{Int}}}=nothing,
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
    sigma_prior::Float64=0.015,
    alpha_a::Float64=1.0,
    beta_a::Float64=1.0,
    active_mask::Union{Nothing, BitVector}=nothing,
    ard_alphas::Union{Nothing, Vector{Float64}}=nothing,
    tau_refractory::Float64=0.003,
    allow_multi_packets::Bool=true,
    channels::Union{Nothing, AbstractVector{Int}}=nothing,
    delta_reach_kw::Union{Nothing, Float64}=nothing,
    occ_density::Float64=0.0
)
    E_m = length(occurrences)
    E_m < 1 && return false
    var_prior = sigma_prior^2
    E_eff = max(sum(occ.amplitude for occ in occurrences; init=0.0), 1.0)
    occ_dict = Dict(occ.id => occ for occ in occurrences)
    birthed_any = false

    # Rule 2: Marginal Occam volume for adding R spatial deformation loadings
    tax_loadings = 0.0
    if active_mask !== nothing && ard_alphas !== nothing
        for r in 1:length(active_mask)
            if active_mask[r]
                alpha_r = ard_alphas[r]
                tax_loadings += 0.5 * log(1.0 + E_eff / (max(alpha_r, 1.0) * var_prior))
            end
        end
    end

    delta_reach = (delta_reach_kw !== nothing) ? delta_reach_kw : max(3.0 * sigma_prior, 0.25)
    scan_channels = (channels === nothing) ? (1:N_channels) : channels
    N_ch_eff = (channels === nothing) ? N_channels : length(channels)
    env_left = isempty(m.packets) ? m.delta_left : minimum(m.packets[q].mu - 4.0 * sqrt(m.packets[q].var) for q in 1:length(m.packets))
    env_right = isempty(m.packets) ? m.delta_right : maximum(m.packets[q].mu + 4.0 * sqrt(m.packets[q].var) for q in 1:length(m.packets))
    proposal_support = max(env_right - env_left, 6.0 * sigma_prior)
    s_left = env_left - delta_reach
    s_right = env_right + delta_reach
    tax_chan = log(Float64(max(1, N_ch_eff)))

    # Unified Packet Birth Scan (Evaluated on Background Spikes + Existing Same-Channel Motif Spikes)
    proposal_support = max(env_right - env_left, 6.0 * sigma_prior)
    s_left = env_left - delta_reach
    s_right = env_right + delta_reach

    occ_perm = sortperm([occ.tau for occ in occurrences])
    occ_sorted = occurrences[occ_perm]
    occ_taus = [occ.tau for occ in occ_sorted]

    max_threads = Threads.maxthreadid()
    tl_cand_times = [Float64[] for _ in 1:max_threads]
    tl_cand_spks  = [Int[] for _ in 1:max_threads]
    tl_cand_lam   = [Float64[] for _ in 1:max_threads]
    for tid in 1:max_threads
        sizehint!(tl_cand_times[tid], 2048)
        sizehint!(tl_cand_spks[tid], 2048)
        sizehint!(tl_cand_lam[tid], 2048)
    end

    best_cands = Vector{CandidateBirth}(undef, N_channels)

    # Step 1: Thread-parallel candidate identification across all channels (Read-only)
    Threads.@threads for chan in scan_channels
        tid = Threads.threadid()
        cand_times_buf = tl_cand_times[tid]
        cand_spks_buf = tl_cand_spks[tid]
        cand_lam_buf = tl_cand_lam[tid]
        empty!(cand_times_buf)
        empty!(cand_spks_buf)
        empty!(cand_lam_buf)

        if !allow_multi_packets && length(m.chan_to_packets[chan]) >= 1
            best_cands[chan] = CandidateBirth(false, chan, -Inf, 0.0, Inf)
            continue
        end

        lam0_chan = compute_effective_bg_rate(chan, 0.5 * (s_left + s_right), occurrences, bg_rates, ou_ctx)

        if chan_spikes !== nothing
            spks_c = chan_spikes[chan]
            for s_idx in spks_c
                as = assign[s_idx]
                t_s = spike_t[s_idx]
                lam_bg = ou_ctx !== nothing ? exp(evaluate_background_log_intensity(ou_ctx, bg_rates, chan, t_s)) : max(lam0_chan, 1e-12)
                if as.event_id == 0
                    i_lo = searchsortedfirst(occ_taus, t_s - s_right)
                    i_hi = searchsortedlast(occ_taus, t_s - s_left)
                    if i_lo <= i_hi
                        for i in i_lo:i_hi
                            occ = occ_sorted[i]
                            lam_curr = compute_channel_explained_rate(m, occ, chan, t_s, lam_bg, active_mask)
                            push!(cand_times_buf, t_s - occ.tau)
                            push!(cand_spks_buf, s_idx)
                            push!(cand_lam_buf, lam_curr)
                        end
                    end
                elseif allow_multi_packets && haskey(occ_dict, as.event_id)
                    occ = occ_dict[as.event_id]
                    rel_t = t_s - occ.tau
                    if s_left <= rel_t <= s_right
                        lam_curr = compute_channel_explained_rate(m, occ, chan, t_s, lam_bg, active_mask)
                        push!(cand_times_buf, rel_t)
                        push!(cand_spks_buf, s_idx)
                        push!(cand_lam_buf, lam_curr)
                    end
                end
            end
        else
            for occ in occurrences
                t_start = max(0.0, occ.tau + s_left)
                t_end = occ.tau + s_right
                idx_a = searchsortedfirst(spike_t, t_start)
                idx_b = searchsortedlast(spike_t, t_end)
                for s_idx in idx_a:idx_b
                    spike_chan[s_idx] != chan && continue
                    as = assign[s_idx]
                    if as.event_id == 0 || (allow_multi_packets && as.event_id == occ.id)
                        t_s = spike_t[s_idx]
                        lam_bg = ou_ctx !== nothing ? exp(evaluate_background_log_intensity(ou_ctx, bg_rates, chan, t_s)) : max(lam0_chan, 1e-12)
                        lam_curr = compute_channel_explained_rate(m, occ, chan, t_s, lam_bg, active_mask)
                        push!(cand_times_buf, t_s - occ.tau)
                        push!(cand_spks_buf, s_idx)
                        push!(cand_lam_buf, lam_curr)
                    end
                end
            end
        end

        if isempty(cand_times_buf)
            best_cands[chan] = CandidateBirth(false, chan, -Inf, 0.0, Inf, 0)
            continue
        end
        existing_packets = m.chan_to_packets[chan]

        tax_chan = compute_channel_tax_birth(chan, m.chan_to_packets, N_ch_eff)
        if isinf(tax_chan)
            best_cands[chan] = CandidateBirth(false, chan, -Inf, 0.0, Inf, 0)
            continue
        end
        occam_birth = tax_loadings + tax_chan

        perm_cand = sortperm(cand_times_buf)
        candidate_rel_times = cand_times_buf[perm_cand]
        candidate_lam = cand_lam_buf[perm_cand]

        existing_mus = Float64[m.packets[p].mu for p in existing_packets]
        mu_bar_cand = isempty(m.packets) ? 0.0 : compute_motif_mu_center(m.packets)
        valid, mu_refined, sig_refined, a_refined, llr_refined, n_spk_win = cusum_fit_top_packet(
            candidate_rel_times, candidate_lam, E_eff, mu_bar_cand, tau_refractory;
            existing_mus=existing_mus, use_gap=true, s_left=s_left, s_right=s_right
        )

        if valid && llr_refined > occam_birth
            best_cands[chan] = CandidateBirth(true, chan, llr_refined, mu_refined, occam_birth, n_spk_win, a_refined, sig_refined)
        else
            best_cands[chan] = CandidateBirth(false, chan, -Inf, 0.0, Inf, 0, 0.0, 0.0)
        end
    end

    # Step 2: Sequential main-thread acceptance, Occam re-check, and motif mutation
    for chan in scan_channels
        cand = best_cands[chan]
        !cand.valid && continue

        if !allow_multi_packets && length(m.chan_to_packets[chan]) >= 1
            continue
        end

        # Re-enforce refractory separation against live packets on this channel
        unimodal_overlap = false
        for p in m.chan_to_packets[chan]
            if abs(cand.mu_refined - m.packets[p].mu) < tau_refractory
                unimodal_overlap = true
                break
            end
        end
        unimodal_overlap && continue

        # Existing-Packet Envelope Dilution Tax on Birth
        sig_birth = cand.sig_refined > 0.0 ? cand.sig_refined : sigma_prior
        new_env_left = min(env_left, cand.mu_refined - 4.0 * sig_birth)
        new_env_right = max(env_right, cand.mu_refined + 4.0 * sig_birth)
        new_proposal_support = max(new_env_right - new_env_left, 6.0 * sigma_prior)
        tax_chan_live = compute_channel_tax_birth(chan, m.chan_to_packets, N_ch_eff)
        isinf(tax_chan_live) && continue

        mu_bar_live = isempty(m.packets) ? cand.mu_refined : compute_motif_mu_center(m.packets)
        bg_r_live = (chan <= length(bg_rates)) ? bg_rates[chan] : 0.5
        ex_rate_live, ov_sum_live = compute_same_channel_interference(cand.mu_refined, sig_birth, chan, m.packets, m.chan_to_packets; exclude_pkt_id=0)
        occam_birth_actual = compute_packet_continuous_and_gap_tax(cand.mu_refined, sig_birth, mu_bar_live, cand.n_spikes; E_occ=E_eff, occ_density=occ_density, bg_rate=bg_r_live, a_p=cand.a_cand, extra_rate=ex_rate_live, overlap_sum=ov_sum_live) + tax_loadings + tax_chan_live
        if cand.best_llr <= occam_birth_actual
            continue
        end

        P_new = length(m.packets) + 1
        init_mass = max(cand.a_cand, 1e-6)
        new_pkt = Packet(P_new, chan, cand.mu_refined, sig_birth * sig_birth, init_mass)
        push!(m.packets, new_pkt)

        R_max = size(m.W, 1)
        new_W = zeros(Float64, R_max, P_new)
        new_W[:, 1:(P_new-1)] = m.W
        m.W = new_W
        push!(m.chan_to_packets[chan], P_new)

        for occ in occurrences
            push!(occ.counts, 0)
            push!(occ.sum_t, 0.0)
            push!(occ.sum_t2, 0.0)
        end

        birthed_any = true
        env_left = new_env_left
        env_right = new_env_right
        proposal_support = new_proposal_support
        s_left = env_left - delta_reach
        s_right = env_right + delta_reach
    end

    if birthed_any
        update_motif_bounds!(m; bg_rates=bg_rates)
    end

    return birthed_any
end

"""
    merge_redundant_packets!(m, occurrences, spike_t, assign, bg_rates, N_channels; ...) -> Int

Merges pairs of overlapping packets on the same channel when a single merged Gaussian
beats the split two-packet model under the exact marginal log-evidence minus Occam tax.
Only tests pairs within 4 * sqrt(var_p + var_q).
"""
function merge_redundant_packets!(
    m::PurePacketMotif,
    occurrences::Vector{PureOccurrence},
    spike_t::Vector{Float64},
    assign::Vector{SpikeAssignment},
    bg_rates::Vector{Float64},
    N_channels::Int;
    ou_ctx::Union{Nothing, ContinuousOUContext}=nothing,
    active_mask::Union{Nothing, BitVector}=nothing,
    ard_alphas::Union{Nothing, Vector{Float64}}=nothing,
    sigma_prior::Float64=0.015,
    occ_density::Float64=0.0
)::Int
    length(m.packets) < 2 && return 0
    isempty(occurrences) && return 0

    E_eff = max(sum(occ.amplitude for occ in occurrences; init=0.0), 1.0)
    var_prior = sigma_prior * sigma_prior
    tax_loadings = 0.0
    if active_mask !== nothing && ard_alphas !== nothing
        for r in 1:min(length(active_mask), length(ard_alphas))
            if active_mask[r]
                tax_loadings += 0.5 * log(1.0 + E_eff / (max(ard_alphas[r], 1.0) * var_prior))
            end
        end
    end

    n_merged = 0
    occ_dict = Dict(occ.id => occ for occ in occurrences)

    for chan in 1:length(m.chan_to_packets)
        while length(m.chan_to_packets[chan]) >= 2
            pkts_c = m.chan_to_packets[chan]
            merged_pair = false
            P_curr = length(m.packets)
            mu_bar_m = compute_motif_mu_center(m.packets)
            bg_r = (chan <= length(bg_rates)) ? max(bg_rates[chan], 1e-12) : 0.5

            for i in 1:(length(pkts_c)-1)
                p = pkts_c[i]
                for j in (i+1):length(pkts_c)
                    q = pkts_c[j]
                    pkt_p = m.packets[p]
                    pkt_q = m.packets[q]

                    # Proximity gate: only test close packets on the same channel
                    abs(pkt_p.mu - pkt_q.mu) <= 4.0 * sqrt(max(pkt_p.var, 1e-8) + max(pkt_q.var, 1e-8)) || continue

                    # Gather spikes assigned to p or q across occurrences
                    dt_all = Float64[]
                    lam_bg_all = Float64[]
                    is_p = Bool[]
                    c_p = 0; c_q = 0
                    for occ in occurrences
                        for s_idx in occ.members
                            as = assign[s_idx]
                            as.event_id == occ.id || continue
                            if as.packet_idx == p || as.packet_idx == q
                                t_s = spike_t[s_idx]
                                push!(dt_all, t_s - occ.tau)
                                lam_bg = ou_ctx !== nothing ? max(exp(evaluate_background_log_intensity(ou_ctx, bg_rates, chan, t_s)), 1e-12) : bg_r
                                push!(lam_bg_all, lam_bg)
                                flag_p = (as.packet_idx == p)
                                push!(is_p, flag_p)
                                flag_p ? (c_p += 1) : (c_q += 1)
                            end
                        end
                    end

                    c_tot = c_p + c_q
                    c_tot < 2 && continue

                    mu_m = mean(dt_all)
                    var_m = max(0.003^2, mean((d - mu_m)^2 for d in dt_all))
                    sig_m = sqrt(var_m)
                    a_m = Float64(c_tot) / E_eff

                    sig_p = sqrt(max(pkt_p.var, 1e-8))
                    sig_q = sqrt(max(pkt_q.var, 1e-8))
                    norm_p = pkt_p.mass / (sqrt(2π) * sig_p)
                    norm_q = pkt_q.mass / (sqrt(2π) * sig_q)
                    norm_m = a_m / (sqrt(2π) * sig_m)

                    llr_split = -E_eff * (pkt_p.mass + pkt_q.mass)
                    llr_merged = -E_eff * a_m
                    @inbounds for idx in eachindex(dt_all)
                        d = dt_all[idx]
                        lb = lam_bg_all[idx]
                        if is_p[idx]
                            dp = d - pkt_p.mu
                            llr_split += log(1.0 + norm_p * exp(-0.5 * dp * dp / pkt_p.var) / lb)
                        else
                            dq = d - pkt_q.mu
                            llr_split += log(1.0 + norm_q * exp(-0.5 * dq * dq / pkt_q.var) / lb)
                        end
                        dm = d - mu_m
                        llr_merged += log(1.0 + norm_m * exp(-0.5 * dm * dm / var_m) / lb)
                    end

                    ex_p, ov_p = compute_same_channel_interference(pkt_p.mu, sig_p, chan, m.packets, m.chan_to_packets; exclude_pkt_id=p)
                    ex_q, ov_q = compute_same_channel_interference(pkt_q.mu, sig_q, chan, m.packets, m.chan_to_packets; exclude_pkt_id=q)
                    tax_p = compute_packet_continuous_and_gap_tax(pkt_p.mu, sig_p, mu_bar_m, c_p; E_occ=E_eff, occ_density=occ_density, bg_rate=bg_r, a_p=pkt_p.mass, extra_rate=ex_p, overlap_sum=ov_p)
                    tax_q = compute_packet_continuous_and_gap_tax(pkt_q.mu, sig_q, mu_bar_m, c_q; E_occ=E_eff, occ_density=occ_density, bg_rate=bg_r, a_p=pkt_q.mass, extra_rate=ex_q, overlap_sum=ov_q)
                    tax_chan_extra = compute_channel_tax_death(chan, m.chan_to_packets, N_channels)
                    tax_split = tax_p + tax_q + 2.0 * tax_loadings + tax_chan_extra

                    # Interference on merged packet excludes both p and q
                    var_p_eff = max(var_m, 1e-8)
                    ex_m = 0.0; ov_m = 0.0
                    for r_id in m.chan_to_packets[chan]
                        (r_id == p || r_id == q) && continue
                        pkt_r = m.packets[r_id]
                        vr = max(pkt_r.var, 1e-8)
                        dtr = mu_m - pkt_r.mu
                        ex_m += max(pkt_r.mass, 0.0) * exp(-0.5 * dtr * dtr / vr) / sqrt(2π * vr)
                        ov_m += exp(-0.5 * dtr * dtr / (var_p_eff + vr))
                    end
                    tax_merged = compute_packet_continuous_and_gap_tax(mu_m, sig_m, mu_bar_m, c_tot; E_occ=E_eff, occ_density=occ_density, bg_rate=bg_r, a_p=a_m, extra_rate=ex_m, overlap_sum=ov_m) + tax_loadings

                    if (llr_merged - tax_merged) > (llr_split - tax_split)
                        # Merge q into p
                        w_sum = max(pkt_p.mass + pkt_q.mass, 1e-6)
                        m.W[:, p] .= (pkt_p.mass .* m.W[:, p] .+ pkt_q.mass .* m.W[:, q]) ./ w_sum
                        m.packets[p] = Packet(p, chan, mu_m, var_m, a_m)

                        # Reassign spikes from q to p and fold occurrence sufficient stats
                        for occ in occurrences
                            occ.counts[p] += occ.counts[q]
                            occ.sum_t[p] += occ.sum_t[q]
                            occ.sum_t2[p] += occ.sum_t2[q]
                            for s_idx in occ.members
                                as = assign[s_idx]
                                if as.event_id == occ.id && as.packet_idx == q
                                    assign[s_idx] = SpikeAssignment(occ.id, p)
                                end
                            end
                        end

                        # Remove packet q and re-index motif/assignments/occurrences
                        survivors = [k_id for k_id in 1:P_curr if k_id != q]
                        P_new = length(survivors)
                        new_packets = Vector{Packet}(undef, P_new)
                        new_W = zeros(Float64, size(m.W, 1), P_new)
                        old_to_new = zeros(Int, P_curr)
                        for (new_k, old_k) in enumerate(survivors)
                            pkt_k = m.packets[old_k]
                            pkt_k.id = new_k
                            new_packets[new_k] = pkt_k
                            new_W[:, new_k] = m.W[:, old_k]
                            old_to_new[old_k] = new_k
                        end
                        m.packets = new_packets
                        m.W = new_W
                        rebuild_inverted_index!(m, N_channels)

                        for occ in occurrences
                            occ.counts = occ.counts[survivors]
                            occ.sum_t = occ.sum_t[survivors]
                            occ.sum_t2 = occ.sum_t2[survivors]
                            for s_idx in occ.members
                                as = assign[s_idx]
                                if as.event_id == occ.id && 1 <= as.packet_idx <= P_curr
                                    assign[s_idx] = SpikeAssignment(occ.id, old_to_new[as.packet_idx])
                                end
                            end
                        end

                        # Anchor handover if p == 1 shifted or q == 1 (p < q so q >= 2)
                        n_merged += 1
                        merged_pair = true
                        break
                    end
                end
                merged_pair && break
            end
            !merged_pair && break
        end
    end

    if n_merged > 0
        project_translational_gauge!(m, active_mask !== nothing ? active_mask : trues(size(m.W, 1)))
        update_motif_bounds!(m; bg_rates=bg_rates)
    end
    return n_merged
end
