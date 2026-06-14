function Tasaki_chain(k, delta; Delta=0)
    H = [2 * (1 + cos(k)) delta * (1 + exp(-1im * k))
         delta * (1 + exp(1im * k)) (1 + Delta) * delta ^ 2]
    evl, est = eigen(Hermitian(H))
    return evl, est
end

function Lieb(k; t=1)
    kx, ky = Tuple(k)
    H = [0 t * (1 + exp(-1im * kx)) t * (1 + exp(-1im * ky))
         t * (1 + exp(1im * kx)) 0 0
         t * (1 + exp(1im * ky)) 0 0]
    evl, est = eigen(Hermitian(H))
    return evl, est
end

function Tasaki_decorated_square(k, delta; Delta=0)
    kx, ky = Tuple(k)
    vx = [1 + exp(-1im * kx), delta, 0]
    vy = [1 + exp(-1im * ky), 0, delta]
    H = vx * vx' + vy * vy'

    if Delta != 0
        H[2,2] += Delta * delta ^ 2
        H[3,3] += Delta * delta ^ 2
    end

    evl, est = eigen(Hermitian(H))
    return evl, est
end
