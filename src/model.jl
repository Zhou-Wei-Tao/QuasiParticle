function Tasaki_model(k, delta; Delta=0)
    H = [2 * (1 + cos(k)) delta * (1 + exp(-1im * k))
         delta * (1 + exp(1im * k)) (1 + Delta) * delta ^ 2]
    evl, est = eigen(Hermitian(H))
    return evl, est
end

