using LinearAlgebra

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

# x, y, vehicle_orientation, steering_angle
pos = [0.0,0.0, pi/4, 0.0]
v = [0.0,0.0,0.0,0.0]
pos_destination = [10.0,10.0]

K = 5 # Rollouts nb
N = 4 # Prediction step nb
epsilon = 0.25; # Error tolerance

for k in 1:K
    x = pos
    Sk = 0
    epsilon = rand()
end