using LinearAlgebra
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
    ε = zeros(2, K, N) # Effective perturbation
    S  = zeros(K) # Cost of rollouts
    # Copy of actual position (x0)
    X  = repeat(reshape(x0, 4, 1), 1, K) # 1. x0 is now a column vector 2. column vector is duplicated K times to have a 4xK matrix

    for t in 1:N
        εt = P.Lc * randn(2, K) # Random perturbation
        # Saturation
        Usat = clamp(U[:,t] .+ ϵt, P.umin, P.umax)
        ϵ[:,:,t] = Usat .- U[:,t]

        # K Rollouts (because X is matrix of 1xK)
        X = kinematic_equation(X, Usat, P)
        # Cost of each Rollout
        q, col = cost_step(X,Usat[1,:],P)
        # Sum of equation 6
        S .+= q .+ P.λ .* vec(U[:,t]' * inv(P.Σ) * ϵt)
    end
    # Last part of S calculation
    S .+= final_cost(X, P)

    # 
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
    K = 1000, N = 30, λ = 1,
    Σ = Diagonal([1.1^2, 0.8^2]),
    Lc = Diagonal([1.1, 0.8]),  # Σ = Lc * Lc'
)

# x, y, vehicle_orientation, steering_angle
# pos = reshape([0.0,0.0, pi/4, 0.0], 4, 1)
# u  = reshape([1.0, 0.2], 2, 1)
# pos_destination = reshape([10.0,10.0], 2, 1)

# K = 5 # Rollouts nb
# N = 4 # Prediction step nb
# epsilon = 0.25; # Error tolerance
