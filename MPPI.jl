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

function mppi_iteration(x0, U, P)
    K, N = P.K, P.N
    ϵ = zeros(2, K, N) # Effective perturbation
    S  = zeros(K) # Cost of rollouts
    # Copy of actual position (x0)
    X  = repeat(reshape(x0, 4, 1), 1, K) # 1. x0 is now a column vector 2. column vector is duplicated K times to have a 4xK matrix

    for t in 1:N
        ϵt = P.Lc * randn(2, K) # Random perturbation
        # Saturation
        Usat = clamp.(U[:,t] .+ ϵt, P.umin, P.umax)
        ϵt = Usat .- U[:,t]
        ϵ[:,:,t] = ϵt

        # K Rollouts (because X is matrix of 1xK)
        X = kinematic_equation(X, Usat, P)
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

    return U, ess
end

function mppi_simulation(x0, P)
    U = zeros(2, P.N)
    U[1, :] .= 1.0 # initial command : V = 1 m/s, γ = 0
    x = copy(x0)
    Tmax = 40.0

    Xhist = [copy(x)]                  # list of visited states
    Uhist = Vector{Vector{Float64}}()  # list of applied commands
    tcalc = Float64[]                  # Time of calculation for each iteration

    for i in 1:round(Int, Tmax / P.dt)

        t0 = time()
        # One MPPI calculation
        U, info = mppi_iteration(x, U, P)
        push!(tcalc, time() - t0)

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
    return (X = X, U = Ua, t = t, tcalc = tcalc)
end

function plot_mppi(R, P)
    # Plot
    plt = plot(aspect_ratio = :equal, xlims = P.arena, ylims = P.arena,
            xlabel = "x (m)", ylabel = "y (m)", title = "MPPI trajectory")

    α = range(0, 2π, length = 100)
    for (i, (xc, yc, r)) in enumerate(P.obstacles)
        plot!(plt, xc .+ r .* cos.(α), yc .+ r .* sin.(α), seriestype = :shape,
            fillcolor = :gray, fillalpha = 0.5, label = i == 1 ? "Obstacles" : "")
    end
    scatter!(plt, [P.goal[1]], [P.goal[2]], marker = :star5, ms = 10,
            color = :green, label = "Objective")
    plot!(plt, R.X[1, :], R.X[2, :], lw = 2, color = :blue, label = "Vehicle")
    display(plt)

    println("Arrivée à t = ", R.t[end], " s")
end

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