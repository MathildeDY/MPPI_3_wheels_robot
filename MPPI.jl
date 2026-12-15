using LinearAlgebra
using Plots

# return true if collision, false otherwise
function collision(pos_vehicle)
    x_v, y_v = pos_vehicle

    circles = [(2.5,2.5,1.0), (7.0,4.5,1.3), (4.0,7.0,1.2), (7.5,8.0,0.8)]
    collision = false

    # circles margin
    margin = 0.2
    
    for (x_c, y_c, R) in circles
        # compute the distance between position - center of obstacle : d² = (x - xc)² + (y - yc)²
        if (x_v - x_c)^2 + (y_v - y_c)^2 <= (R + margin)^2
            return true
        end
    end

    return false
end

function kinematic_equation(X, U, P)
    x, y, θ, ψ = X[1,:], X[2,:], X[3,:], X[4,:]
    V, γ = U[1,:], U[2,:]

    Xn = similar(X)
    # We use the actual state, not the one at t+1, for all lines
    Xn[1,:] .= x .+ P.dt .* V .* cos.(θ)
    Xn[2,:] .= y .+ P.dt .* V .* sin.(θ)
    Xn[3,:] .= θ .+ P.dt .* V ./ P.D .* tan.(ψ)
    Xn[4,:] .= clamp.(ψ .+ P.dt .* γ, -P.psimax, P.psimax) # Force the result between -psimax and +psimax.

    return Xn
end

P = (
    D = 0.5,   
    dt = 0.1,
    Vmin = 0.0,
    Vmax = 3.0,
    gmin = -1.5, 
    gmax = 1.5, 
    psimax = 0.6,
)

x0 = reshape([0.0, 0.0, 0.0, 0.2], 4, 1)   # matrice 4x1 (K = 1)
u  = reshape([1.0, 0.2], 2, 1)             # matrice 2x1

x1 = kinematic_equation(x0, u, P)
x2 = kinematic_equation(x1, u, P)

# x, y, vehicle_orientation, steering_angle
# pos = [0.0,0.0, pi/4, 0.0]
# v = [0.0,0.0,0.0,0.0]
# pos_destination = [10.0,10.0]

# K = 5 # Rollouts nb
# N = 4 # Prediction step nb
# epsilon = 0.25; # Error tolerance

# for k in 1:K
#     x = pos
#     Sk = 0
#     epsilon = rand()
# end