function Tasaki_model(k, delta; Delta=0)
    H = [2 * (1 + cos(k)) delta * (1 + exp(-1im * k))
         delta * (1 + exp(1im * k)) (1 + Delta) * delta ^ 2]
    evl, est = eigen(Hermitian(H))
    return evl, est
end

function spin_down_electron_PED(Q, energies, Umesh, U)
    Nspin = size(energies, 1)
    Nb = size(energies, 2)
    Nsub = size(Umesh, 3)

    M₀ = zeros(ComplexF64, Nspin, Nb, Nsub)
    for s = 1:Nspin, k = 0:Nb-1, n = 1:Nsub
        M₀[s,k+1,n] = conj(Umesh[s,k+1,n,1]) * Umesh[s,k+1,n,1]
    end

    val = 0.0
    for n = 1:Nsub
        val += U[n]/Nb * sum(M₀[1,:,n]) * M₀[2,mod1(Q + 1, Nb),n]
    end

    return val + energies[2,mod1(Q + 1, Nb),1]
end

function spin_down_electron2_PED(Q, energies, Umesh, U)
    Nspin = size(energies, 1)
    Nb = size(energies, 2)
    Nsub = size(Umesh, 3)

    M₀ = zeros(ComplexF64, Nspin, Nb, Nsub, 2, 2)
    for s = 1:Nspin, k = 0:Nb-1, n = 1:Nsub, μ = 1:2, ν = 1:2
        M₀[s,k+1,n,μ,ν] = conj(Umesh[s,k+1,n,μ]) * Umesh[s,k+1,n,ν]
    end

    hamiltonian = zeros(ComplexF64, 2, 2)
    for μ₁ = 1:2
        hamiltonian[μ₁,μ₁] = energies[2,mod1(Q + 1, Nb),μ₁]
        for μ = 1:2
            val = 0.0
            for n = 1:Nsub
                val += U[n]/Nb * sum(M₀[1,:,n,1,1]) * M₀[2,mod1(Q + 1, Nb),n,μ,μ₁]
            end
            hamiltonian[μ,μ₁] += val
        end
    end
    evl, est = eigen(Hermitian(hamiltonian))
    return evl, est
end

function one_magnon_PED(Q, energies, Umesh, U)
    Nspin = size(energies, 1)
    Nb = size(energies, 2)
    Nsub = size(Umesh, 3)

    kinetics = zeros(Nb, Nb)
    for k₁ = 0:Nb-1
        k₂ = mod(k₁ + Q, Nb)
        kinetics[k₁+1,k₁+1] = energies[2,k₂+1,1] - energies[1,k₁+1,1]
    end

    M = zeros(ComplexF64, Nspin, Nb, Nb, Nsub)
    for s = 1:Nspin, k = 0:Nb-1, q = 0:Nb-1, n = 1:Nsub
        kpq = mod(k + q, Nb)    # p short for plus
        M[s,k+1,q+1,n] = conj(Umesh[s,kpq+1,n,1]) * Umesh[s,k+1,n,1]
    end
    Msum₀ = zeros(ComplexF64, Nspin, Nsub)
    for s = 1:Nspin, n = 1:Nsub
        val = 0.0 + 0.0im
        for k′ = 0:Nb-1
            val += M[s,k′+1,1,n]
        end
        Msum₀[s,n] = val
    end

    hubbard = zeros(ComplexF64, Nb, Nb)
    for k₁ = 0:Nb-1
        k₂ = mod(k₁ + Q, Nb)
        val = 0.0 + 0.0im
        for n = 1:Nsub
            val += U[n]/Nb * Msum₀[1,n] * M[2,k₂+1,1,n]
        end
        hubbard[k₁+1,k₁+1] += val
        for q = 0:Nb-1
            k₁pq = mod(k₁ + q, Nb)      # p short for plus
            val = 0.0 + 0.0im
            for n = 1:Nsub
                val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n]) * M[2,k₂+1,q+1,n]
            end
            hubbard[k₁pq+1,k₁+1] += val
        end
    end

    evl, est = eigen(Hermitian(kinetics + hubbard))
    return evl, est
end

function one_magnon2_PED(Q, energies, Umesh, U)
    Nspin = size(energies, 1)
    Nb = size(energies, 2)
    Nsub = size(Umesh, 3)

    kinetics = zeros(2Nb, 2Nb)
    for k₁ = 0:Nb-1, μ₂ = 1:2
        k₂ = mod(k₁ + Q, Nb)
        idx = 2k₁ + μ₂
        kinetics[idx,idx] = energies[2,k₂+1,μ₂] - energies[1,k₁+1,1]
    end

    M = zeros(ComplexF64, Nspin, Nb, Nb, Nsub, 2, 2)
    for s = 1:Nspin, k = 0:Nb-1, q = 0:Nb-1, n = 1:Nsub, μ = 1:2, ν = 1:2
        kpq = mod(k + q, Nb)    # p short for plus
        M[s,k+1,q+1,n,μ,ν] = conj(Umesh[s,kpq+1,n,μ]) * Umesh[s,k+1,n,ν]
    end
    Msum₀ = zeros(ComplexF64, Nspin, Nsub)
    for s = 1:Nspin, n = 1:Nsub
        val = 0.0 + 0.0im
        for k′ = 0:Nb-1
            val += M[s,k′+1,1,n,1,1]
        end
        Msum₀[s,n] = val
    end

    hubbard = zeros(ComplexF64, 2Nb, 2Nb)
    for k₁ = 0:Nb-1
        k₂ = mod(k₁ + Q, Nb)
        for μ₂ = 1:2, μ = 1:2
            idx₁ = 2k₁ + μ
            idx₂ = 2k₁ + μ₂
            val = 0.0 + 0.0im
            for n = 1:Nsub
                val += U[n]/Nb * Msum₀[1,n] * M[2,k₂+1,1,n,μ,μ₂]
            end
            hubbard[idx₁,idx₂] += val

            for q = 0:Nb-1
                k₁pq = mod(k₁ + q, Nb)      # p short for plus
                idx₃ = 2k₁pq + μ
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n,1,1]) * M[2,k₂+1,q+1,n,μ,μ₂]
                end
                hubbard[idx₃,idx₂] += val
            end
        end
    end

    evl, est = eigen(Hermitian(kinetics + hubbard))
    return evl, est
end

function one_magnon_spectrum(Q, Umesh, energies, states, omegalims; delta=0.01)
    # 计算one-magnon谱函数
    Nb = size(Umesh, 2)
    Ns = length(energies)   # PED得到本征态的数量 (也是每个本征态中成分基矢的数量)
    Nsub = size(Umesh, 3)
    spectrums = zeros(length(omegalims))

    # 预计算矩阵 conj(U^{↓}_{nl}(k + Q)) * U^{↑}_{nl}(k), 其中U为幺正变换矩阵 (Umesh)
    M = zeros(ComplexF64, Nsub, Nb)
    for n = 1:Nsub, k = 0:Nb-1
        kpq = mod(k + Q, Nb)    # kpq short for k plus Q
        M[n,k+1] = conj(Umesh[2,kpq+1,n,1]) * Umesh[1,k+1,n,1]
    end

    for (i, omega) in enumerate(omegalims)
        rgf = 0.0 + 0.0im           # rgf stands for retarded green function
        for m = 1:Ns
            omegamq = energies[m]
            state = states[:,m]
            val = 0.0 + 0.0im
            for c = 1:Ns
                val += sum(M[:,c]) * state[c]
            end
            rgf += 1/Nb * abs2(val) / (omega - omegamq + 1im * delta)
        end
        spectrums[i] = -1/π * imag(rgf)
    end
    return spectrums
end

function spin_polaron_udd_PED(Q, energies, Umesh, U)
    # 一个自旋向上空穴和两个自旋向下电子的PED计算
    Nspin = size(energies, 1)
    Nb = size(energies, 2)
    Nsub = size(Umesh, 3)

    # 构建不重复的基矢索引表, (k₁, k₂, k₃) => index, 0 ≤ k₁ ≤ Nb - 1, 0 ≤ k₂ < k₃ ≤ Nb - 1, 其中 k₂ + k₃ - k₁ = Q
    table = Dict{NTuple{3, Int}, Int}()
    for k₁ = 0:Nb-1, k₂ = 0:Nb-1
        k₃ = mod(Q + k₁ - k₂, Nb)
        if k₂ < k₃
            table[(k₁, k₂, k₃)] = length(table) + 1
        end
    end

    # 经过Hubbard项散射之后, (k₁′, k₂′, k₃′)应当与基矢索引表中的(k₁, k₂, k₃)相匹配
    function index(basis)
        k₁, k₂, k₃ = mod.(basis, Nb)
        permute = 0
        if k₂ == k₃
            return 0, nothing
        end
        if k₂ > k₃
            k₂, k₃ = k₃, k₂
            permute += 1
        end
        return (-1) ^ permute, table[(k₁, k₂, k₃)]
    end

    # 构建Hamiltonian矩阵, 包括动能项和Hubbard项
    L = length(table)
    kinetics = zeros(L, L)
    for (basis, idx) in table
        k₁, k₂, k₃ = basis
        e₁ = energies[1,k₁+1,1]
        e₂ = energies[2,k₂+1,1]
        e₃ = energies[2,k₃+1,1]
       kinetics[idx,idx] = e₃ + e₂ - e₁
    end

    # 计算Hubbard项之前, 首先预计算矩阵 M^{sigma}_{n}(k, q) = conj(U^{sigma}_{nl}(k+q)) * U^{sigma}_{nl}(k), 其中U为幺正变换矩阵 (Umesh)
    M = zeros(ComplexF64, Nspin, Nb, Nb, Nsub)
    for s = 1:Nspin, k = 0:Nb-1, q = 0:Nb-1, n = 1:Nsub
        kpq = mod(k + q, Nb)    # p short for plus
        M[s,k+1,q+1,n] = conj(Umesh[s,kpq+1,n,1]) * Umesh[s,k+1,n,1]
    end
    Msum₀ = zeros(ComplexF64, Nspin, Nsub)
    for s = 1:Nspin, n = 1:Nsub
        Msum₀[s,n] = sum(M[s,:,1,n])
    end

    hubbard = zeros(ComplexF64, L, L)
    for (basis, idx) in table
        k₁, k₂, k₃ = basis
        val = 0.0 + 0.0im
        for n = 1:Nsub
            val += U[n]/Nb * Msum₀[1,n] * (M[2,k₃+1,1,n] + M[2,k₂+1,1,n])
        end
        hubbard[idx,idx] += val
        for q = 0:Nb-1
            # 通过转移动量q, 散射到不同基矢上的项包含2部分
            # (k₁, k₂, k₃) -> (k₁+q, k₂+q, k₃)
            factor, idx′ = index((k₁+q, k₂+q, k₃))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n]) * M[2,k₂+1,q+1,n]
                end
                hubbard[idx′,idx] += factor * val
            end
            
            # (k₁, k₂, k₃) -> (k₁+q, k₂, k₃+q)
            factor, idx′ = index((k₁+q, k₂, k₃+q))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n]) * M[2,k₃+1,q+1,n]
                end
                hubbard[idx′,idx] += factor * val
            end

        end
    end

    evl, est = eigen(Hermitian(kinetics + hubbard))
    return evl, est, table
end

function spin_polaron2_udd_PED(Q, energies, Umesh, U)
    # 一个自旋向上空穴和两个自旋向下电子的PED计算
    Nspin = size(energies, 1)
    Nb = size(energies, 2)
    Nsub = size(Umesh, 3)

    # 构建不重复的基矢索引表, (k₁, k₂, k₃, μ₂, μ₃) => index, 0 ≤ k₁ ≤ Nb - 1, 0 ≤ k₂ < k₃ ≤ Nb - 1, 其中 k₂ + k₃ - k₁ = Q
    table = Dict{NTuple{5, Int}, Int}()
    for k₁ = 0:Nb-1, k₂ = 0:Nb-1
        k₃ = mod(Q + k₁ - k₂, Nb)
        for μ₂ = 1:2, μ₃ = 1:2
            if μ₂ == μ₃ && k₂ < k₃
                table[(k₁, k₂, k₃, μ₂, μ₃)] = length(table) + 1
            elseif μ₂ < μ₃
                table[(k₁, k₂, k₃, μ₂, μ₃)] = length(table) + 1
            end
        end
    end

    # 经过Hubbard项散射之后, (k₁′, k₂′, k₃′, μ₂′, μ₃′)应当与基矢索引表中的(k₁, k₂, k₃, μ₂, μ₃)相匹配
    function index(basis)
        k₁, k₂, k₃, μ₂, μ₃ = basis
        k₁, k₂, k₃ = mod.([k₁, k₂, k₃], Nb)
        permute = 0
        if μ₂ == μ₃ && k₂ == k₃
            return 0, nothing
        end
        if μ₂ == μ₃ && k₂ > k₃
            k₂, k₃ = k₃, k₂
            permute += 1
        elseif μ₂ > μ₃
            k₂, k₃ = k₃, k₂
            μ₂, μ₃ = μ₃, μ₂
            permute += 1
        end
        return (-1) ^ permute, table[(k₁, k₂, k₃, μ₂, μ₃)]
    end

    # 构建Hamiltonian矩阵, 包括动能项和Hubbard项
    L = length(table)
    kinetics = zeros(L, L)
    for (basis, idx) in table
        k₁, k₂, k₃, μ₂, μ₃ = basis
        e₁ = energies[1,k₁+1,1]
        e₂ = energies[2,k₂+1,μ₂]
        e₃ = energies[2,k₃+1,μ₃]
        kinetics[idx,idx] = e₃ + e₂ - e₁
    end

    # 计算Hubbard项之前, 首先预计算矩阵 M^{sigma}_{n}(k, q, μ, ν) = conj(U^{sigma}_{nmu}(k+q)) * U^{sigma}_{nnu}(k), 其中U为幺正变换矩阵 (Umesh)
    M = zeros(ComplexF64, Nspin, Nb, Nb, Nsub, 2, 2)
    for s = 1:Nspin, k = 0:Nb-1, q = 0:Nb-1, n = 1:Nsub, μ = 1:2, ν = 1:2
        kpq = mod(k + q, Nb)    # p short for plus
        M[s,k+1,q+1,n,μ,ν] = conj(Umesh[s,kpq+1,n,μ]) * Umesh[s,k+1,n,ν]
    end
    Msum₀ = zeros(ComplexF64, Nsub)
    for n = 1:Nsub
        Msum₀[n] = sum(M[1,:,1,n,1,1])
    end

    hubbard = zeros(ComplexF64, L, L)
    for (basis, idx) in table
        k₁, k₂, k₃, μ₂, μ₃ = basis
        for μ = 1:2
            # (k₁, k₂, k₃, μ₂, μ₃) -> (k₁, k₂, k₃, μ, μ₃)
            factor, idx′ = index((k₁, k₂, k₃, μ, μ₃))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += U[n]/Nb * Msum₀[n] * M[2,k₂+1,1,n,μ,μ₂]
                end
                hubbard[idx′,idx] += factor * val
            end

            # (k₁, k₂, k₃, μ₂, μ₃) -> (k₁, k₂, k₃, μ₂, μ)
            factor, idx′ = index((k₁, k₂, k₃, μ₂, μ))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += U[n]/Nb * Msum₀[n] * M[2,k₃+1,1,n,μ,μ₃]
                end
                hubbard[idx′,idx] += factor * val
            end
        end

        for q = 0:Nb-1, μ = 1:2
            # 通过转移动量q, 散射到不同基矢上的项包含2部分
            # (k₁, k₂, k₃, μ₂, μ₃) -> (k₁+q, k₂+q, k₃, μ, μ₃)
            factor, idx′ = index((k₁+q, k₂+q, k₃, μ, μ₃))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n,1,1]) * M[2,k₂+1,q+1,n,μ,μ₂]
                end
                hubbard[idx′,idx] += factor * val
            end

            # (k₁, k₂, k₃, μ₂, μ₃) -> (k₁+q, k₂, k₃+q, μ₂, μ)
            factor, idx′ = index((k₁+q, k₂, k₃+q, μ₂, μ))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n,1,1]) * M[2,k₃+1,q+1,n,μ,μ₃]
                end
                hubbard[idx′,idx] += factor * val
            end
        end
    end

    evl, est = eigen(Hermitian(kinetics + hubbard))
    return evl, est, table
end

function spin_polaron_udd_spectrum(Umesh, energies, states, table, omegalims; delta=0.01)
    # 计算two-magnon谱函数
    Nb = size(Umesh, 2)
    Ns = length(table)   # PED得到每个本征态中成分基矢的数量
    spectrums = zeros(length(omegalims))

    # 预计算矩阵
    M = zeros(ComplexF64, Ns)
    for (basis, idx) in table
        k₁, k₂, k₃ = basis
        # 探针：1/N^{1/2} * sum_{i} c^{†}_{iB↓} * beta^†_{iA}
        M[idx] = (conj(Umesh[2,k₃+1,2,1]) * conj(Umesh[2,k₂+1,1,1]) - conj(Umesh[2,k₂+1,2,1]) * conj(Umesh[2,k₃+1,1,1])) * Umesh[1,k₁+1,1,1]
    end

    for (i, omega) in enumerate(omegalims)
        rgf = 0.0 + 0.0im           # rgf stands for retarded green function
        for m = 1:Ns
            omegamq = energies[m]
            state = states[:,m]
            val = 0.0 + 0.0im
            for c = 1:Ns
                val += M[c] * state[c]
            end
            rgf += 1/Nb^2 * abs2(val) / (omega - omegamq + 1im * delta)
        end
        spectrums[i] = -1/π * imag(rgf)
    end
    return spectrums
end

function spin_polaron_uud_PED(Q, energies, Umesh, U)
    # 两个自旋向上空穴和一个自旋向下电子的PED计算
    Nspin = size(energies, 1)
    Nb = size(energies, 2)
    Nsub = size(Umesh, 3)

    # 构建不重复的基矢索引表, (k₁, k₂, k₃) => index, 0 ≤ k₁ < k₂ ≤ Nb - 1, 0 ≤ k₃ ≤ Nb - 1, 其中 k₃ - k₁ - k₂ = Q
    table = Dict{NTuple{3, Int}, Int}()
    for k₁ = 0:Nb-1, k₃ = 0:Nb-1
        k₂ = mod(k₃ - k₁ - Q, Nb)
        if k₁ < k₂
            table[(k₁, k₂, k₃)] = length(table) + 1
        end
    end

    # 经过Hubbard项散射之后, (k₁′, k₂′, k₃′)应当与基矢索引表中的(k₁, k₂, k₃)相匹配
    function index(basis)
        k₁, k₂, k₃ = mod.(basis, Nb)
        permute = 0
        if k₁ == k₂
            return 0, nothing
        end
        if k₁ > k₂
            k₁, k₂ = k₂, k₁
            permute += 1
        end
        return (-1) ^ permute, table[(k₁, k₂, k₃)]
    end

    # 构建Hamiltonian矩阵, 包括动能项和Hubbard项
    L = length(table)
    kinetics = zeros(L, L)
    for (basis, idx) in table
        k₁, k₂, k₃ = basis
        e₁ = energies[1,k₁+1,1]
        e₂ = energies[1,k₂+1,1]
        e₃ = energies[2,k₃+1,1]
       kinetics[idx,idx] = e₃ - e₂ - e₁
    end

    # 计算Hubbard项之前, 首先预计算矩阵 M^{sigma}_{n}(k, q) = conj(U^{sigma}_{nl}(k+q)) * U^{sigma}_{nl}(k), 其中U为幺正变换矩阵 (Umesh)
    M = zeros(ComplexF64, Nspin, Nb, Nb, Nsub)
    for s = 1:Nspin, k = 0:Nb-1, q = 0:Nb-1, n = 1:Nsub
        kpq = mod(k + q, Nb)    # p short for plus
        M[s,k+1,q+1,n] = conj(Umesh[s,kpq+1,n,1]) * Umesh[s,k+1,n,1]
    end
    Msum₀ = zeros(ComplexF64, Nspin, Nsub)
    for s = 1:Nspin, n = 1:Nsub
        Msum₀[s,n] = sum(M[s,:,1,n])
    end

    hubbard = zeros(ComplexF64, L, L)
    for (basis, idx) in table
        k₁, k₂, k₃ = basis
        val = 0.0 + 0.0im
        for n = 1:Nsub
            val += U[n]/Nb * Msum₀[1,n] * M[2,k₃+1,1,n]
        end
        hubbard[idx,idx] += val
        for q = 0:Nb-1
            # 通过转移动量q, 散射到不同基矢上的项包含2部分
            # (k₁, k₂, k₃) -> (k₁, k₂+q, k₃+q)
            factor, idx′ = index((k₁, k₂+q, k₃+q))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₂+1,q+1,n]) * M[2,k₃+1,q+1,n]
                end
                hubbard[idx′,idx] += factor * val
            end
            
            # (k₁, k₂, k₃) -> (k₁+q, k₂, k₃+q)
            factor, idx′ = index((k₁+q, k₂, k₃+q))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n]) * M[2,k₃+1,q+1,n]
                end
                hubbard[idx′,idx] += factor * val
            end

        end
    end

    evl, est = eigen(Hermitian(kinetics + hubbard))
    return evl, est, table
end

function spin_polaron_uud_spectrum(Umesh, energies, states, table, omegalims; delta=0.01)
    # 计算two-magnon谱函数
    Nb = size(Umesh, 2)
    Ns = length(table)   # PED得到每个本征态中成分基矢的数量
    spectrums = zeros(length(omegalims))

    # 预计算矩阵
    M = zeros(ComplexF64, Ns)
    for (basis, idx) in table
        k₁, k₂, k₃ = basis
        # 探针：1/N^{1/2} * sum_{i} beta^†_{iA} * c_{iB↑}
        M[idx] = conj(Umesh[2,k₃+1,1,1]) * (Umesh[1,k₂+1,1,1] * Umesh[1,k₁+1,2,1] - Umesh[1,k₁+1,1,1] * Umesh[1,k₂+1,2,1])
    end

    for (i, omega) in enumerate(omegalims)
        rgf = 0.0 + 0.0im           # rgf stands for retarded green function
        for m = 1:Ns
            omegamq = energies[m]
            state = states[:,m]
            val = 0.0 + 0.0im
            for c = 1:Ns
                val += M[c] * state[c]
            end
            rgf += 1/Nb^2 * abs2(val) / (omega - omegamq + 1im * delta)
        end
        spectrums[i] = -1/π * imag(rgf)
    end
    return spectrums
end

function two_magnon_PED(Q, energies, Umesh, U)
    Nspin = size(energies, 1)
    Nb = size(energies, 2)
    Nsub = size(Umesh, 3)

    # 构建不重复的基矢索引表, (k₁, k₂, k₃, k₄) => index, 0 ≤ k₁ < k₂ ≤ Nb - 1, 0 ≤ k₃ < k₄ ≤ Nb - 1, 其中 k₃ + k₄ - k₁ - k₂ = Q
    table = Dict{NTuple{4, Int}, Int}()
    for k₁ = 0:Nb-1, k₂ = k₁+1:Nb-1, k₃ = 0:Nb-1
        k₄ = mod(Q + k₁ + k₂ - k₃, Nb)
        if k₃ < k₄
            table[(k₁, k₂, k₃, k₄)] = length(table) + 1
        end
    end

    # 经过Hubbard项散射之后, (k₁′, k₂′, k₃′, k₄′)应当与基矢索引表中的(k₁, k₂, k₃, k₄)相匹配
    function index(basis)
        k₁, k₂, k₃, k₄ = mod.(basis, Nb)
        permute = 0
        if k₁ == k₂ || k₃ == k₄
            return 0, nothing
        end
        if k₁ > k₂
            k₁, k₂ = k₂, k₁
            permute += 1
        end
        if k₃ > k₄
            k₃, k₄ = k₄, k₃
            permute += 1
        end
        return (-1) ^ permute, table[(k₁, k₂, k₃, k₄)]
    end

    # 构建Hamiltonian矩阵, 包括动能项和Hubbard项
    L = length(table)
    kinetics = zeros(L, L)
    for (basis, idx) in table
        k₁, k₂, k₃, k₄ = basis
        e₁ = energies[1,k₁+1,1]
        e₂ = energies[1,k₂+1,1]
        e₃ = energies[2,k₃+1,1]
        e₄ = energies[2,k₄+1,1]
        kinetics[idx,idx] = e₃ + e₄ - e₁ - e₂
    end

    # 计算Hubbard项之前, 首先预计算矩阵 M^{sigma}_{n}(k, q) = conj(U^{sigma}_{nl}(k+q)) * U^{sigma}_{nl}(k), 其中U为幺正变换矩阵 (Umesh)
    M = zeros(ComplexF64, Nspin, Nb, Nb, Nsub)
    for s = 1:Nspin, k = 0:Nb-1, q = 0:Nb-1, n = 1:Nsub
        kpq = mod(k + q, Nb)    # p short for plus
        M[s,k+1,q+1,n] = conj(Umesh[s,kpq+1,n,1]) * Umesh[s,k+1,n,1]
    end
    Msum₀ = zeros(ComplexF64, Nspin, Nsub)
    for s = 1:Nspin, n = 1:Nsub
        Msum₀[s,n] = sum(M[s,:,1,n])
    end

    hubbard = zeros(ComplexF64, L, L)
    for (basis, idx) in table
        k₁, k₂, k₃, k₄ = basis
        val = 0.0 + 0.0im
        for n = 1:Nsub
            val += U[n]/Nb * Msum₀[1,n] * (M[2,k₄+1,1,n] + M[2,k₃+1,1,n])
        end
        hubbard[idx,idx] += val
        for q = 0:Nb-1
            # 通过转移动量q, 散射到不同基矢上的项包含4部分
            # (k₁, k₂, k₃, k₄) -> (k₁, k₂+q, k₃, k₄+q)
            factor, idx′ = index((k₁, k₂+q, k₃, k₄+q))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₂+1,q+1,n]) * M[2,k₄+1,q+1,n]
                end
                hubbard[idx′,idx] += factor * val
            end
            
            # (k₁, k₂, k₃, k₄) -> (k₁, k₂+q, k₃+q, k₄)
            factor, idx′ = index((k₁, k₂+q, k₃+q, k₄))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₂+1,q+1,n]) * M[2,k₃+1,q+1,n]
                end
                hubbard[idx′,idx] += factor * val
            end

            # (k₁, k₂, k₃, k₄) -> (k₁+q, k₂, k₃, k₄+q)
            factor, idx′ = index((k₁+q, k₂, k₃, k₄+q))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n]) * M[2,k₄+1,q+1,n]
                end
                hubbard[idx′,idx] += factor * val
            end
            
            # (k₁, k₂, k₃, k₄) -> (k₁+q, k₂, k₃+q, k₄)
            factor, idx′ = index((k₁+q, k₂, k₃+q, k₄))
            if !(idx′ === nothing)
                val = 0.0 + 0.0im
                for n = 1:Nsub
                    val += -U[n]/Nb * conj(M[1,k₁+1,q+1,n]) * M[2,k₃+1,q+1,n]
                end
                hubbard[idx′,idx] += factor * val
            end
        end
    end

    evl, est = eigen(Hermitian(kinetics + hubbard))
    return evl, est, table
end

function two_magnon_spectrum(Umesh, energies, states, table, omegalims; delta=0.01)
    # 计算two-magnon谱函数
    Nb = size(Umesh, 2)
    Ns = length(table)   # PED得到每个本征态中成分基矢的数量
    spectrums = zeros(length(omegalims))

    # 预计算矩阵
    M = zeros(ComplexF64, Ns)
    for (basis, idx) in table
        k₁, k₂, k₃, k₄ = basis
        # 探针：1/N^{1/2} * sum_{i} beta^†_{iA} * beta^†_{iB}
        M[idx] = (conj(Umesh[2,k₄+1,1,1]) * conj(Umesh[2,k₃+1,2,1]) - conj(Umesh[2,k₃+1,1,1]) * conj(Umesh[2,k₄+1,2,1])) * 
                    (Umesh[1,k₂+1,2,1] * Umesh[1,k₁+1,1,1] - Umesh[1,k₁+1,2,1] * Umesh[1,k₂+1,1,1])
    end

    for (i, omega) in enumerate(omegalims)
        rgf = 0.0 + 0.0im           # rgf stands for retarded green function
        for m = 1:Ns
            omegamq = energies[m]
            state = states[:,m]
            val = 0.0 + 0.0im
            for c = 1:Ns
                val += M[c] * state[c]
            end
            rgf += 1/Nb^3 * abs2(val) / (omega - omegamq + 1im * delta)
        end
        spectrums[i] = -1/π * imag(rgf)
    end
    return spectrums
end
;

# Check the momentum-space dimension and grid size.
# To keep the physical input explicit, both dim and Nk are required.
# Even in one dimension, use Nk=(N,) instead of Nk=N.
function _qp_check_Nk(dim, Nk)
    if !(dim isa Integer) || dim < 1
        error("dim must be a positive integer.")
    end
    if !(Nk isa Tuple)
        error("Nk must be a Tuple. For one dimension, use Nk=(N,).")
    end
    if length(Nk) != dim
        error("length(Nk) must be equal to dim.")
    end
    if !all(n -> n isa Integer && n > 0, Nk)
        error("All entries of Nk must be positive integers.")
    end
    return Nk
end

# The linear momentum index is 0-based, matching momentum labels 0, 1, ..., N-1.
# Julia's LinearIndices / CartesianIndices are 1-based, so we shift by +/- 1.
function _qp_linear_index(k, Nk)
    k₁ = mod.(Tuple(k), Nk) .+ 1
    return LinearIndices(Nk)[CartesianIndex(k₁...)] - 1
end

# Convert a 0-based linear index to a multi-component momentum label.
function _qp_momentum_tuple(ik, Nk)
    return Tuple(CartesianIndices(Nk)[ik+1]) .- 1
end

# Momentum addition. The modulo is applied component by component, not on
# the linear index itself.
function _qp_add_momentum(ik, iq, Nk)
    k = _qp_momentum_tuple(ik, Nk)
    q = _qp_momentum_tuple(iq, Nk)
    return _qp_linear_index(ntuple(a -> k[a] + q[a], length(Nk)), Nk)
end

# Precompute the Hartree term E[ik, μ, ν] and scattering matrix
# S[ih, ie, iq, μ, ν] used by quasiparticle(). Umesh is assumed to have shape
# Umesh[spin, ik, n, band], and the spin-up ferromagnetic background occupies
# band 1. All bands contained in Umesh are kept in E and S.
function _E_and_S(Umesh, U; dim, Nk)
    Nk_tuple = _qp_check_Nk(dim, Nk)
    Nmom = prod(Nk_tuple)

    if ndims(Umesh) != 4
        error("Umesh must have shape Umesh[spin, ik, n, band].")
    end
    if size(Umesh, 1) < 2
        error("Umesh must contain both spin sectors.")
    end
    if size(Umesh, 2) != Nmom
        error("size(Umesh, 2) must be equal to prod(Nk).")
    end
    if length(U) != size(Umesh, 3)
        error("length(U) must be equal to size(Umesh, 3).")
    end

    Nsub = size(Umesh, 3)
    nband = size(Umesh, 4)
    T = promote_type(ComplexF64, eltype(Umesh), eltype(U))
    E = zeros(T, Nmom, nband, nband)
    S = zeros(T, Nmom, Nmom, Nmom, nband, nband)
    invN = 1 / Nmom

    # Sum_k M_up(k, 0) for each sublattice/orbital. This is the spin-up
    # density factor generated by the fully occupied ferromagnetic background.
    Mup_sum₀ = zeros(T, Nsub)
    for n = 1:Nsub, ik = 0:Nmom-1
        Mup_sum₀[n] += conj(Umesh[1,ik+1,n,1]) * Umesh[1,ik+1,n,1]
    end

    # Hartree term:
    # E(k) = sum_n U[n] * (1/N sum_k' M_up(k', 0)) * M_down(k, 0).
    for ik = 0:Nmom-1, μ = 1:nband, ν = 1:nband
        val = zero(T)
        for n = 1:Nsub
            Mdown₀ = conj(Umesh[2,ik+1,n,μ]) * Umesh[2,ik+1,n,ν]
            val += U[n] * invN * Mup_sum₀[n] * Mdown₀
        end
        E[ik+1,μ,ν] = val
    end

    # Scattering matrix:
    # S(kh, ke, q) = 1/N sum_n U[n] M_up(kh + q, -q) M_down(ke, q).
    # The momentum additions kh+q and ke+q are performed with component-wise
    # periodic boundary conditions through _qp_add_momentum.
    for ih = 0:Nmom-1, ie = 0:Nmom-1, iq = 0:Nmom-1
        ihpq = _qp_add_momentum(ih, iq, Nk_tuple)
        iepq = _qp_add_momentum(ie, iq, Nk_tuple)
        for μ = 1:nband, ν = 1:nband
            val = zero(T)
            for n = 1:Nsub
                Mup = conj(Umesh[1,ih+1,n,1]) * Umesh[1,ihpq+1,n,1]
                Mdown = conj(Umesh[2,iepq+1,n,μ]) * Umesh[2,ie+1,n,ν]
                val += U[n] * invN * Mup * Mdown
            end
            S[ih+1,ie+1,iq+1,μ,ν] = val
        end
    end

    return E, S
end

# Total momentum of a basis state: Q = sum(k_down) - sum(k_hole).
function _qp_total_momentum(holes, electrons, Nk)
    dim = length(Nk)
    total = zeros(Int, dim)
    for ik in electrons
        k = _qp_momentum_tuple(ik, Nk)
        for a = 1:dim
            total[a] += k[a]
        end
    end
    for ik in holes
        k = _qp_momentum_tuple(ik, Nk)
        for a = 1:dim
            total[a] -= k[a]
        end
    end
    return Tuple(mod.(total, Nk))
end

function _qp_permutation_sign(order)
    inversions = 0
    for i = 1:length(order), j = i+1:length(order)
        inversions += order[i] > order[j]
    end
    return iseven(inversions) ? 1 : -1
end

# Generate all ways to choose nparticle fermions from nmode single-particle modes.
# Each mode can appear at most once, so the Pauli principle is enforced here.
function _qp_combinations(nmode, nparticle)
    configs = Vector{Vector{Int}}()
    chosen = Int[]

    function visit(start, left)
        if left == 0
            push!(configs, copy(chosen))
            return
        end
        for mode = start:(nmode - left)
            push!(chosen, mode)
            visit(mode + 1, left - 1)
            pop!(chosen)
        end
    end

    visit(0, nparticle)
    return configs
end

# Put a basis state into a unique canonical order and return the fermionic sign.
# holes: linear momentum indices of spin-up holes.
# electrons: linear momentum indices of spin-down electrons.
# bands: band indices of the spin-down electrons.
function _qp_canonical_basis(holes, electrons, bands)
    holes_vec = collect(holes)
    electrons_vec = collect(electrons)
    bands_vec = collect(bands)

    hole_order = sortperm(holes_vec)
    holes_sorted = holes_vec[hole_order]
    if length(unique(holes_sorted)) != length(holes_sorted)
        return 0, nothing
    end

    electron_order = sortperm(1:length(electrons_vec), by=i -> (bands_vec[i], electrons_vec[i]))
    electrons_sorted = electrons_vec[electron_order]
    bands_sorted = bands_vec[electron_order]
    electron_modes = collect(zip(bands_sorted, electrons_sorted))
    if length(unique(electron_modes)) != length(electron_modes)
        return 0, nothing
    end

    factor = _qp_permutation_sign(hole_order) * _qp_permutation_sign(electron_order)
    return factor, (Tuple(holes_sorted), Tuple(electrons_sorted), Tuple(bands_sorted))
end

# Build the many-body basis table at fixed total momentum Q.
function _qp_basis_table(ne, nh, nband, Qidx, Nk)
    Nmom = prod(Nk)
    Qtuple = Tuple(mod.(Qidx, Nk))
    table = Dict{Tuple, Int}()

    hole_configs = _qp_combinations(Nmom, nh)
    electron_configs = _qp_combinations(Nmom * nband, ne)

    for holes in hole_configs, electron_modes in electron_configs
        electrons = [mod(mode, Nmom) for mode in electron_modes]
        bands = [div(mode, Nmom) + 1 for mode in electron_modes]
        if _qp_total_momentum(holes, electrons, Nk) == Qtuple
            _, basis = _qp_canonical_basis(holes, electrons, bands)
            if basis !== nothing && !haskey(table, basis)
                table[basis] = length(table) + 1
            end
        end
    end

    return table
end

function _qp_is_single_Q(Q, dim)
    if dim == 1
        return Q isa Number || Q isa Tuple
    end
    return (Q isa Tuple && length(Q) == dim) ||
           (Q isa AbstractVector && length(Q) == dim && all(x -> x isa Number, Q))
end

# Convert the input Q to integer grid coordinates.
# If g === nothing, Q is assumed to already be an integer grid coordinate.
# If g is provided, Q is treated as a physical momentum and projected back
# to the discrete reciprocal-lattice grid.
function _qp_Q_to_index(Q, Nk, g)
    dim = length(Nk)
    if g === nothing
        if dim == 1
            q = Q isa Tuple ? Q[1] : Q
            return (mod(Int(q), Nk[1]),)
        end
        return Tuple(mod.(Int.(collect(Q)), Nk))
    end

    if dim == 1
        qidx = round(Int, Q / g * Nk[1])
        return (mod(qidx, Nk[1]),)
    end

    G = g isa AbstractMatrix ? g : hcat(g...)
    coeff = G \ collect(Q)
    qidx = round.(Int, coeff .* collect(Nk))
    err = maximum(abs.(coeff .* collect(Nk) .- qidx))
    if err > 1e-8
        error("Q is not on the discrete momentum grid defined by Nk and g.")
    end
    return Tuple(mod.(qidx, Nk))
end

function _quasiparticle_single(ne, nh, nband, Qidx, energies, E, S, Nk; return_hamiltonian=false)
    Nmom = prod(Nk)
    table = _qp_basis_table(ne, nh, nband, Qidx, Nk)
    L = length(table)
    hamiltonian = zeros(ComplexF64, L, L)

    for (basis, idx) in table
        holes, electrons, bands = basis

        # Kinetic term: spin-down electrons contribute positively, while
        # spin-up holes correspond to removed ground-state electrons.
        kinetic = 0.0
        for ih in holes
            kinetic -= energies[1, ih+1, 1]
        end
        for p = 1:ne
            kinetic += energies[2, electrons[p]+1, bands[p]]
        end
        hamiltonian[idx, idx] += kinetic

        # Hartree term: each spin-down electron feels the mean field generated
        # by the flat-band ferromagnetic background. For nband > 1, E may mix
        # different bands at the same momentum.
        for p = 1:ne, μ = 1:nband
            new_bands = collect(bands)
            new_bands[p] = μ
            factor, new_basis = _qp_canonical_basis(holes, electrons, new_bands)
            if new_basis !== nothing
                val = E[electrons[p]+1, μ, bands[p]]
                hamiltonian[table[new_basis], idx] += factor * val
            end
        end

        # Scattering term: any spin-up hole and any spin-down electron can
        # exchange momentum q. S is stored with the positive convention chosen
        # by the caller, so the Hamiltonian receives -S.
        for h = 1:nh, p = 1:ne, iq = 0:Nmom-1, μ = 1:nband
            new_holes = collect(holes)
            new_electrons = collect(electrons)
            new_bands = collect(bands)
            new_holes[h] = _qp_add_momentum(holes[h], iq, Nk)
            new_electrons[p] = _qp_add_momentum(electrons[p], iq, Nk)
            new_bands[p] = μ

            factor, new_basis = _qp_canonical_basis(new_holes, new_electrons, new_bands)
            if new_basis !== nothing
                val = -S[holes[h]+1, electrons[p]+1, iq+1, μ, bands[p]]
                hamiltonian[table[new_basis], idx] += factor * val
            end
        end
    end

    values, vectors = eigen(Hermitian(hamiltonian))
    if return_hamiltonian
        return (values=values, vectors=vectors, table=table, hamiltonian=hamiltonian)
    end
    return (values=values, vectors=vectors, table=table)
end

"""
    quasiparticle(ne, nh, nband, Q, energies, E, S; dim, Nk, g=nothing, return_hamiltonian=false)
    quasiparticle(ne, nh, nband, Q, energies, Umesh, U; dim, Nk, g=nothing, return_hamiltonian=false)

Compute generic quasiparticle excitations above the flat-band ferromagnetic
ground state.

Arguments:
- `ne`: number of spin-down electrons in the excitation.
- `nh`: number of spin-up holes in the excitation.
- `nband`: number of bands available to spin-down electrons. For example,
  `1` keeps only the lowest band, while `2` keeps the lowest two bands.
- `Q`: total momentum. It may be a single momentum or a collection of momenta.
  If `g` is provided, `Q` is interpreted as a physical momentum; otherwise it
  is interpreted as an integer grid coordinate.
- `energies`: single-particle energies in linear momentum-index form,
  `energies[spin, ik, band]`.
- `E`: precomputed Hartree term with shape `E[ik, μ, ν]`. Keep the band
  indices even when `nband=1`.
- `S`: precomputed scattering matrix with shape `S[ih, ie, iq, μ, ν]`. Keep
  the band indices even when `nband=1`.
- `Umesh`: unitary transformation matrix with shape `Umesh[spin, ik, n, band]`.
  When this method is used, `E` and `S` are computed once internally and then
  reused for all requested total momenta.
- `U`: on-site Hubbard interaction on each sublattice/orbital.
- `dim`: momentum-space dimension. This must be provided explicitly.
- `Nk`: number of momentum grid points along each reciprocal-lattice direction.
  This must be a Tuple, e.g. `Nk=(48,)` in one dimension and `Nk=(48, 48)` in
  two dimensions.
- `g`: reciprocal lattice vectors. If omitted, `Q` is treated as an integer
  grid coordinate.

Returns a named tuple with `values`, `vectors`, and `table`. If
`return_hamiltonian=true`, the returned tuple also includes `hamiltonian`.
"""
function quasiparticle(ne, nh, nband, Q, energies,
                       E::AbstractArray{<:Any,3},
                       S::AbstractArray{<:Any,5};
                       dim, Nk, g=nothing, return_hamiltonian=false)
    Nk_tuple = _qp_check_Nk(dim, Nk)
    Nmom = prod(Nk_tuple)
    if ndims(E) != 3 || size(E, 1) != Nmom || size(E, 2) < nband || size(E, 3) < nband
        error("E must have shape E[ik, μ, ν], with size(E, 1)=prod(Nk) and band dimensions at least nband.")
    end
    if ndims(S) != 5 || size(S, 1) != Nmom || size(S, 2) != Nmom || size(S, 3) != Nmom ||
       size(S, 4) < nband || size(S, 5) < nband
        error("S must have shape S[ih, ie, iq, μ, ν], with the first three dimensions equal to prod(Nk) and band dimensions at least nband.")
    end

    if !_qp_is_single_Q(Q, dim)
        return [quasiparticle(ne, nh, nband, q, energies, E, S;
                              dim=dim, Nk=Nk_tuple, g=g, return_hamiltonian=return_hamiltonian)
                for q in Q]
    end

    Qidx = _qp_Q_to_index(Q, Nk_tuple, g)
    return _quasiparticle_single(ne, nh, nband, Qidx, energies, E, S, Nk_tuple;
                                 return_hamiltonian=return_hamiltonian)
end

function quasiparticle(ne, nh, nband, Q, energies,
                       Umesh::AbstractArray{<:Any,4},
                       U::AbstractVector;
                       dim, Nk, g=nothing, return_hamiltonian=false)
    E, S = _E_and_S(Umesh, U; dim=dim, Nk=Nk)
    return quasiparticle(ne, nh, nband, Q, energies, E, S;
                         dim=dim, Nk=Nk, g=g, return_hamiltonian=return_hamiltonian)
end

function _probe_phase(ik, r, Nk, sign)
    k = _qp_momentum_tuple(ik, Nk)
    phase = sum(k[a] * r[a] / Nk[a] for a = 1:length(Nk))
    return exp(sign * 2pi * 1im * phase)
end

function _probe_det(matrix)
    n = size(matrix, 1)
    return n == 0 ? one(eltype(matrix)) : det(matrix)
end

function _probe_electron_element(op, ik, μ, Umesh, Nk)
    dim = length(Nk)
    r = op.r isa Tuple ? op.r : Tuple(op.r)
    sub = op.sub
    if length(r) != dim || !(sub isa Integer) || sub < 1 || sub > size(Umesh, 3)
        error("Each electron probe operator must provide valid fields (r, sub).")
    end
    return _probe_phase(ik, r, Nk, -1) * conj(Umesh[2,ik+1,sub,μ])
end

function _probe_hole_element(op, ik, Umesh, Nk)
    dim = length(Nk)
    r = op.r isa Tuple ? op.r : Tuple(op.r)
    sub = op.sub
    if length(r) != dim || !(sub isa Integer) || sub < 1 || sub > size(Umesh, 3)
        error("Each hole probe operator must provide valid fields (r, sub).")
    end
    return _probe_phase(ik, r, Nk, +1) * Umesh[1,ik+1,sub,1]
end

"""
    probe(Q, table, Umesh; holes, electrons, dim, Nk)

Project an ordered real-space composite probe operator into the canonical
many-body basis stored in `table`. The return value is a vector whose `idx`-th
entry is the coefficient of the `idx`-th basis state.

Each item in `holes` or `electrons` is a named tuple `(r=(...), sub=n)`, where
`r` is the unit-cell offset and `sub` is the sublattice/orbital index. The order
inside `holes` and `electrons` is the operator order. The function uses
determinants to include the fermionic signs needed to map that operator order to
the canonical order used by `table`.

Examples in one dimension with two sublattices `A=1`, `B=2`:

```julia
A = 1; B = 2

# Single spin-down electron on sublattice A.
p = probe(Q, table, Umesh;
          holes=[],
          electrons=[(r=(0,), sub=A)],
          dim=1, Nk=(Nb,))

# Same-cell magnon summed over A and B.
p = probe(Q, table, Umesh; holes=[(r=(0,), sub=A)], electrons=[(r=(0,), sub=A)], dim=1, Nk=(Nb,)) +
    probe(Q, table, Umesh; holes=[(r=(0,), sub=B)], electrons=[(r=(0,), sub=B)], dim=1, Nk=(Nb,))

# UDD spin polaron: c†_{A↓} c†_{B↓} c_{A↑}.
p = probe(Q, table, Umesh;
          holes=[(r=(0,), sub=A)],
          electrons=[(r=(0,), sub=A), (r=(0,), sub=B)],
          dim=1, Nk=(Nb,))

# UUD spin polaron matching the old convention.
p = probe(Q, table, Umesh;
          holes=[(r=(0,), sub=B), (r=(0,), sub=A)],
          electrons=[(r=(0,), sub=A)],
          dim=1, Nk=(Nb,))

# Two-magnon probe matching the old convention.
p = probe(Q, table, Umesh;
          holes=[(r=(0,), sub=A), (r=(0,), sub=B)],
          electrons=[(r=(0,), sub=B), (r=(0,), sub=A)],
          dim=1, Nk=(Nb,))
```
"""
function probe(Q, table, Umesh; holes, electrons, dim, Nk)
    Nk_tuple = _qp_check_Nk(dim, Nk)
    holes = collect(holes)
    electrons = collect(electrons)
    nh = length(holes)
    ne = length(electrons)

    probe_vector = zeros(ComplexF64, length(table))
    for (basis, idx) in table
        basis_holes, basis_electrons, basis_bands = basis
        if length(basis_holes) != nh || length(basis_electrons) != ne
            error("The number of probe operators must match the particle content of table.")
        end

        electron_matrix = Matrix{ComplexF64}(undef, ne, ne)
        for row = 1:ne, col = 1:ne
            electron_matrix[row,col] = _probe_electron_element(
                electrons[row], basis_electrons[col], basis_bands[col], Umesh, Nk_tuple
            )
        end

        hole_matrix = Matrix{ComplexF64}(undef, nh, nh)
        for row = 1:nh, col = 1:nh
            hole_matrix[row,col] = _probe_hole_element(
                holes[row], basis_holes[col], Umesh, Nk_tuple
            )
        end

        probe_vector[idx] = _probe_det(electron_matrix) * _probe_det(hole_matrix)
    end

    return probe_vector
end

function _spectral_normalization(result, Nk)
    basis = first(keys(result.table))
    nh = length(basis[1])
    ne = length(basis[2])
    return 1 / prod(Nk)^(nh + ne - 1)
end

function _spectral_function_single(result, omegalims, probe_vector; Nk, eta=0.01)
    if length(probe_vector) != length(result.table)
        error("length(probe_vector) must be equal to length(result.table).")
    end

    prefactor = _spectral_normalization(result, Nk)
    spectra = zeros(Float64, length(omegalims))

    for (i, omega) in enumerate(omegalims)
        rgf = 0.0 + 0.0im
        for m = 1:length(result.values)
            state = result.vectors[:,m]
            amplitude = sum(probe_vector[c] * state[c] for c = 1:length(probe_vector))
            rgf += prefactor * abs2(amplitude) / (omega - result.values[m] + 1im * eta)
        end
        spectra[i] = -imag(rgf) / π
    end

    return spectra
end

"""
    spectral_function(result, omegalims, probe_vector; Nk, eta=0.01)
    spectral_function(results, omegalims, probe_vectors; Nk, eta=0.01)

Compute the spectral function from quasiparticle eigenvalues/eigenvectors and a
probe coefficient vector.

The probe vector is usually produced by

    p = probe(Q, result.table, Umesh; holes=..., electrons=..., dim=dim, Nk=Nk)

The contraction convention follows the older spectrum functions in this file:
the matrix element for eigenstate `m` is computed as

`sum(probe_vector[c] * result.vectors[c,m])`.

The momentum-sum normalization is included internally as
`1 / prod(Nk)^(ne + nh - 1)`, where `ne` and `nh` are inferred from
`result.table`.
"""
function spectral_function(result::NamedTuple, omegalims, probe_vector; Nk, eta=0.01)
    return _spectral_function_single(result, omegalims, probe_vector; Nk=Nk, eta=eta)
end

function spectral_function(results::AbstractVector, omegalims, probe_vectors::AbstractVector; Nk, eta=0.01)
    if length(results) != length(probe_vectors)
        error("length(results) must be equal to length(probe_vectors).")
    end

    spectra = zeros(Float64, length(results), length(omegalims))
    for (i, (result, probe_vector)) in enumerate(zip(results, probe_vectors))
        spectra[i,:] = _spectral_function_single(result, omegalims, probe_vector; Nk=Nk, eta=eta)
    end
    return spectra
end
