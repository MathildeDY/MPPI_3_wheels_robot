using LinearAlgebra
using Random
using Plots

# return true if collision, false otherwise
function collision(x, y, P)

    # Outside of arena counts as collision
    xmin, xmax = P.arena
    if x < xmin || x > xmax || y < xmin || y > xmax
        return true
    end
    
    # Obstacle collision ?
    for (x_c, y_c, R) in P.obstacles
        # compute the distance between position - center of obstacle : d² = (x - xc)² + (y - yc)²
        if (x - x_c)^2 + (y - y_c)^2 <= (R + P.margin)^2
            return true
        end
    end

    return false
end

function kinematic_equation(X, U, P)
    x, y, θ, ψ = X[1,:], X[2,:], X[3,:], X[4,:]
    V, γ = U[1,:], U[2,:]

    Xn = similar(X)
    # Euler
    Xn[1,:] .= x .+ P.dt .* V .* cos.(θ)
    Xn[2,:] .= y .+ P.dt .* V .* sin.(θ)
    Xn[3,:] .= θ .+ P.dt .* V ./ P.D .* tan.(ψ)
    Xn[4,:] .= clamp.(ψ .+ P.dt .* γ, -P.psimax, P.psimax) # Force the result between -psimax and +psimax.

    return Xn
end

function cost_step(X, V, P)
    x, y = X[1,:], X[2,:]
    v = vec(V)

    d = sqrt.((x .- P.goal[1]).^2 .+ (y .- P.goal[2]).^2)
    vdes = min.(P.vref, P.kv .* d)
    col  = collision.(x, y, Ref(P))

    q = P.ωd .* d.^2 .+ P.ωv .* (v .- vdes).^2 + P.Ccol .* col

    return q, col
end

function final_cost(X, P)
    x, y = X[1,:], X[2,:]

    # dN^2 = || p - pN ||^2
    dN = (x .- P.goal[1]).^2 .+ (y .- P.goal[2]).^2
    Φ = P.ωf .* dN

    return Φ
end

function mppi_iteration(x0, U, P, keep_rollouts = false)
    K, N = P.K, P.N
    ϵ = zeros(2, K, N) # Effective perturbation
    S  = zeros(K) # Cost of rollouts
    # Copy of actual position (x0)
    X  = repeat(reshape(x0, 4, 1), 1, K) # 1. x0 is now a column vector 2. column vector is duplicated K times to have a 4xK matrix

    # Storage for all rollout trajectories (only when requested, for plotting)
    Xr = keep_rollouts ? zeros(4, K, N + 1) : nothing
    keep_rollouts && (Xr[:, :, 1] = X)

    for t in 1:N
        ϵt = P.Lc * randn(2, K) # Random perturbation
        # Saturation
        Usat = clamp.(U[:,t] .+ ϵt, P.umin, P.umax)
        ϵt = Usat .- U[:,t]
        ϵ[:,:,t] = ϵt

        # K Rollouts (because X is matrix of 1xK)
        X = kinematic_equation(X, Usat, P)
        keep_rollouts && (Xr[:, :, t+1] = X) # save state of every rollout
        # Cost of each Rollout
        q, col = cost_step(X,Usat[1,:],P)
        # Sum of equation 6
        S .+= q .+ P.λ .* vec(U[:,t]' * inv(P.Σ) * ϵt)
    end
    # Last part of S calculation
    S .+= final_cost(X, P)

    # Weights
    ρ = minimum(S)
    ωk = exp.(-(S .- ρ) ./ P.λ)
    ωk ./= sum(ωk) # exp(-(S .- ρ) ./ P.λ) / sum(exp(-(S .- ρ) ./ P.λ))

    # Update command
    for t in 1:N
        U[:,t] .+= ϵ[:,:,t] * ωk
    end
    # Saturation command
    U .= clamp.(U, P.umin, P.umax)

    ess = 1 / sum(ωk.^2) # ESS

    return U, (ess = ess, w = ωk, Xr = Xr)
end

function mppi_simulation(x0, P, snap_times = [0.0, 2.0, 5.0])
    U = zeros(2, P.N)
    U[1, :] .= 1.0 # initial command : V = 1 m/s, γ = 0
    x = copy(x0)
    Tmax = 40.0

    Xhist = [copy(x)]                  # list of visited states
    Uhist = Vector{Vector{Float64}}()  # list of applied commands
    tcalc = Float64[]                  # Time of calculation for each iteration

    ess_hist = Float64[]                 # ESS at each iteration
    snaps = []                        # rollouts saved at snap_times

    for i in 1:round(Int, Tmax / P.dt)

        t_now = (i - 1) * P.dt
        keep  = any(abs.(t_now .- snap_times) .< P.dt / 2)   # is t_now a snapshot time?

        t0 = time()
        # One MPPI calculation
        U, info = mppi_iteration(x, U, P, keep)
        push!(tcalc, time() - t0)
        push!(ess_hist, info.ess)

        # Plot purpose
        if keep
            # Weighted mean trajectory: sum_k w_k * X_k  -> 4 x (N+1)
            Xmean = dropdims(sum(info.Xr .* reshape(info.w, 1, :, 1), dims = 2), dims = 2)
            push!(snaps, (t = t_now, Xr = info.Xr, w = info.w, Xmean = Xmean))
        end

        # Apply u0 at the vehicle
        u0 = U[:, 1]
        x = vec(kinematic_equation(reshape(x, 4, 1), reshape(u0, 2, 1), P))

        # Shift U : (u1, ..., uN-1, uN-1)
        U = hcat(U[:, 2:end], U[:, end])

        # Saving data
        push!(Xhist, copy(x))
        push!(Uhist, u0)

        # If arrived then break
        if norm(x[1:2] .- P.goal) <= P.tolerance
            break
        end
    end

    X  = reduce(hcat, Xhist) # 4 x (n+1) : one column for each instant
    Ua = reduce(hcat, Uhist) # 2 x n
    t  = (0:size(X, 2) - 1) .* P.dt

    return (X = X, U = Ua, t = t, tcalc = tcalc, ess = ess_hist, snaps = snaps)
end

# Draw obstacles (gray), collision zone (dotted) and goal on an existing plot
function plot_obstacles!(plt, P)
    α = range(0, 2π, length = 100)
    for (i, (xc, yc, r)) in enumerate(P.obstacles)
        plot!(plt, xc .+ r .* cos.(α), yc .+ r .* sin.(α), seriestype = :shape,
              fillcolor = :gray, fillalpha = 0.5, label = i == 1 ? "Obstacles" : "")
        plot!(plt, xc .+ (r + P.margin) .* cos.(α), yc .+ (r + P.margin) .* sin.(α),
              ls = :dot, color = :black, label = "")
    end
    scatter!(plt, [P.goal[1]], [P.goal[2]], marker = :star5, ms = 10,
             color = :green, label = "Goal")
    return plt
end

function plot_mppi(R, P)
    plt = plot(aspect_ratio = :equal, xlims = P.arena, ylims = P.arena,
           xlabel = "x (m)", ylabel = "y (m)", title = "MPPI trajectory")
    plot_obstacles!(plt, P)
    plot!(plt, R.X[1, :], R.X[2, :], lw = 2, color = :blue, label = "Vehicle")
    display(plt)
    # savefig(plt, "figures/trajectoire.png")

    # --- Q3: rollouts at t = 0, 2, 5 s
    for s in R.snaps
        p = plot(aspect_ratio = :equal, xlims = P.arena, ylims = P.arena,
                xlabel = "x (m)", ylabel = "y (m)", title = "Rollouts at t = $(s.t) s")
        plot_obstacles!(p, P)

        # All rollouts (1 out of 5 for readability), light gray
        idx = 1:5:P.K
        plot!(p, s.Xr[1, idx, :]', s.Xr[2, idx, :]', color = :lightgray, alpha = 0.5, label = "")

        # 10 rollouts with the highest weights, orange
        best = partialsortperm(s.w, 1:10, rev = true)
        plot!(p, s.Xr[1, best, :]', s.Xr[2, best, :]', color = :orange, lw = 1.5,
            label = permutedims(["Highest weights"; fill("", 9)]))

        # Weighted mean trajectory, red
        plot!(p, s.Xmean[1, :], s.Xmean[2, :], color = :red, lw = 3, label = "Weighted mean")

        # Executed trajectory and current position
        plot!(p, R.X[1, :], R.X[2, :], color = :blue, ls = :dash, label = "Executed trajectory")
        scatter!(p, [s.Xr[1, 1, 1]], [s.Xr[2, 1, 1]], color = :blue, ms = 6, label = "")
        display(p)
        # savefig(p, "figures/rollouts_t$(round(Int, s.t)).png")
    end

    # --- Q4: commands with bounds
    tu = R.t[1:end-1]                        # one command per interval -> n values
    pV = plot(tu, R.U[1, :], label = "V(t)", ylabel = "V (m/s)")
    hline!(pV, [P.Vmin, P.Vmax], ls = :dash, color = :red, label = "Bounds")
    pγ = plot(tu, R.U[2, :], label = "γ(t)", ylabel = "γ (rad/s)", xlabel = "t (s)")
    hline!(pγ, [P.γmin, P.γmax], ls = :dash, color = :red, label = "Bounds")
    p_cmd = plot(pV, pγ, layout = (2, 1))
    display(p_cmd)
    #savefig(p_cmd, "figures/commandes.png")

    # --- Q5: steering angle and minimum distance to obstacles
    p_psi = plot(R.t, R.X[4, :], label = "ψ(t)", xlabel = "t (s)", ylabel = "ψ (rad)")
    hline!(p_psi, [-P.psimax, P.psimax], ls = :dash, color = :red, label = "±ψmax")
    display(p_psi)
    #savefig(p_psi, "figures/psi.png")

    dmin = [min_dist_obstacles(R.X[1, j], R.X[2, j], P) for j in axes(R.X, 2)]
    p_d = plot(R.t, dmin, label = "dmin(t)", xlabel = "t (s)", ylabel = "dmin (m)")
    hline!(p_d, [P.margin], ls = :dash, color = :red, label = "Collision threshold (margin)")
    display(p_d)
    #savefig(p_d, "figures/dmin.png")

    # --- Q6: summary
    arrived = norm(R.X[1:2, end] .- P.goal) <= P.tolerance
    t_calc  = R.tcalc[2:end]                 # skip 1st iteration (includes JIT compilation)

    println("Arrival time         : ", arrived ? "$(R.t[end]) s" : "goal not reached")
    println("Min dist to obstacles: ", round(minimum(dmin), digits = 3), " m (to edge)")
    println("Mean computation time: ", round(1000 * sum(t_calc) / length(t_calc), digits = 2),
            " ms / iteration")
    println("Mean ESS             : ", round(sum(R.ess) / length(R.ess), digits = 2), " / ", P.K)
end

# Distance from point (x, y) to the closest obstacle edge (negative if inside)
min_dist_obstacles(x, y, P) =
    minimum(sqrt((x - xc)^2 + (y - yc)^2) - r for (xc, yc, r) in P.obstacles)

P = (
    # Vehicle paramaters
    D = 0.5,   
    dt = 0.1,
    Vmin = 0.0, Vmax = 3.0,
    γmin = -1.5, γmax = 1.5, 
    psimax = 0.6,
    umin = [0.0, -1.5], # [Vmin, γmin]
    umax = [3.0, 1.5], # [Vmax, γmax]

    # Environnement
    goal = [10.0, 10.0],
    tolerance = 0.25,
    arena = (-1.0, 11.0),
    # x, y, R
    obstacles = [(2.5, 2.5, 1.0), (4.0, 7.0, 1.2), (7.0, 4.5, 1.3), (7.5, 8.0, 0.8)],
    margin = 0.2,

    # Cost
    ωd = 1.0, ωv = 0.5, vref = 2.0, kv = 1.0, ωf = 10.0, Ccol = 1e4,

    # MPPI parameters
    K = 1000, N = 30, λ = 1.0,
    Σ = Diagonal([1.1^2, 0.8^2]),
    Lc = Diagonal([1.1, 0.8]),  # Σ = Lc * Lc'
)


# x, y, vehicle_orientation, steering_angle
x0 = [0.0, 0.0, π/4, 0.0]
R  = mppi_simulation(x0, P)

plot_mppi(R, P)