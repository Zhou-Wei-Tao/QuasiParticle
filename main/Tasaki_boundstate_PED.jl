function Tasaki_model(k, δ; Δ=0)
    H = [2 * (1 + cos(k)) δ * (1 + exp(-1im * k))
         δ * (1 + exp(1im * k)) (1 + Δ) * δ ^ 2]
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

function one_magnon_spectrum(Q, Umesh, energies, states, ωlims; δ=0.01)
    # 计算one-magnon谱函数
    Nb = size(Umesh, 2)
    Ns = length(energies)   # PED得到本征态的数量 (也是每个本征态中成分基矢的数量)
    Nsub = size(Umesh, 3)
    spectrums = zeros(length(ωlims))

    # 预计算矩阵 conj(U^{↓}_{nl}(k + Q)) * U^{↑}_{nl}(k), 其中U为幺正变换矩阵 (Umesh)
    M = zeros(ComplexF64, Nsub, Nb)
    for n = 1:Nsub, k = 0:Nb-1
        kpq = mod(k + Q, Nb)    # kpq short for k plus Q
        M[n,k+1] = conj(Umesh[2,kpq+1,n,1]) * Umesh[1,k+1,n,1]
    end

    for (i, ω) in enumerate(ωlims)
        rgf = 0.0 + 0.0im           # rgf stands for retarded green function
        for m = 1:Ns
            ωmq = energies[m]
            state = states[:,m]
            val = 0.0 + 0.0im
            for c = 1:Ns
                val += sum(M[:,c]) * state[c]
            end
            rgf += 1/Nb * abs2(val) / (ω - ωmq + 1im * δ)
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

    # 计算Hubbard项之前, 首先预计算矩阵 M^{σ}_{n}(k, q) = conj(U^{σ}_{nl}(k+q)) * U^{σ}_{nl}(k), 其中U为幺正变换矩阵 (Umesh)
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

    # 计算Hubbard项之前, 首先预计算矩阵 M^{σ}_{n}(k, q, μ, ν) = conj(U^{σ}_{nμ}(k+q)) * U^{σ}_{nν}(k), 其中U为幺正变换矩阵 (Umesh)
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

function spin_polaron_udd_spectrum(Umesh, energies, states, table, ωlims; δ=0.01)
    # 计算two-magnon谱函数
    Nb = size(Umesh, 2)
    Ns = length(table)   # PED得到每个本征态中成分基矢的数量
    spectrums = zeros(length(ωlims))

    # 预计算矩阵
    M = zeros(ComplexF64, Ns)
    for (basis, idx) in table
        k₁, k₂, k₃ = basis
        # 探针：1/N^{1/2} * sum_{i} c^{†}_{iB↓} * β^†_{iA}
        M[idx] = (conj(Umesh[2,k₃+1,2,1]) * conj(Umesh[2,k₂+1,1,1]) - conj(Umesh[2,k₂+1,2,1]) * conj(Umesh[2,k₃+1,1,1])) * Umesh[1,k₁+1,1,1]
    end

    for (i, ω) in enumerate(ωlims)
        rgf = 0.0 + 0.0im           # rgf stands for retarded green function
        for m = 1:Ns
            ωmq = energies[m]
            state = states[:,m]
            val = 0.0 + 0.0im
            for c = 1:Ns
                val += M[c] * state[c]
            end
            rgf += 1/Nb^2 * abs2(val) / (ω - ωmq + 1im * δ)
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

    # 计算Hubbard项之前, 首先预计算矩阵 M^{σ}_{n}(k, q) = conj(U^{σ}_{nl}(k+q)) * U^{σ}_{nl}(k), 其中U为幺正变换矩阵 (Umesh)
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

function spin_polaron_uud_spectrum(Umesh, energies, states, table, ωlims; δ=0.01)
    # 计算two-magnon谱函数
    Nb = size(Umesh, 2)
    Ns = length(table)   # PED得到每个本征态中成分基矢的数量
    spectrums = zeros(length(ωlims))

    # 预计算矩阵
    M = zeros(ComplexF64, Ns)
    for (basis, idx) in table
        k₁, k₂, k₃ = basis
        # 探针：1/N^{1/2} * sum_{i} β^†_{iA} * c_{iB↑}
        M[idx] = conj(Umesh[2,k₃+1,1,1]) * (Umesh[1,k₂+1,1,1] * Umesh[1,k₁+1,2,1] - Umesh[1,k₁+1,1,1] * Umesh[1,k₂+1,2,1])
    end

    for (i, ω) in enumerate(ωlims)
        rgf = 0.0 + 0.0im           # rgf stands for retarded green function
        for m = 1:Ns
            ωmq = energies[m]
            state = states[:,m]
            val = 0.0 + 0.0im
            for c = 1:Ns
                val += M[c] * state[c]
            end
            rgf += 1/Nb^2 * abs2(val) / (ω - ωmq + 1im * δ)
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

    # 计算Hubbard项之前, 首先预计算矩阵 M^{σ}_{n}(k, q) = conj(U^{σ}_{nl}(k+q)) * U^{σ}_{nl}(k), 其中U为幺正变换矩阵 (Umesh)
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

function two_magnon_spectrum(Umesh, energies, states, table, ωlims; δ=0.01)
    # 计算two-magnon谱函数
    Nb = size(Umesh, 2)
    Ns = length(table)   # PED得到每个本征态中成分基矢的数量
    spectrums = zeros(length(ωlims))

    # 预计算矩阵
    M = zeros(ComplexF64, Ns)
    for (basis, idx) in table
        k₁, k₂, k₃, k₄ = basis
        # 探针：1/N^{1/2} * sum_{i} β^†_{iA} * β^†_{iB}
        M[idx] = (conj(Umesh[2,k₄+1,1,1]) * conj(Umesh[2,k₃+1,2,1]) - conj(Umesh[2,k₃+1,1,1]) * conj(Umesh[2,k₄+1,2,1])) * 
                    (Umesh[1,k₂+1,2,1] * Umesh[1,k₁+1,1,1] - Umesh[1,k₁+1,2,1] * Umesh[1,k₂+1,1,1])
    end

    for (i, ω) in enumerate(ωlims)
        rgf = 0.0 + 0.0im           # rgf stands for retarded green function
        for m = 1:Ns
            ωmq = energies[m]
            state = states[:,m]
            val = 0.0 + 0.0im
            for c = 1:Ns
                val += M[c] * state[c]
            end
            rgf += 1/Nb^3 * abs2(val) / (ω - ωmq + 1im * δ)
        end
        spectrums[i] = -1/π * imag(rgf)
    end
    return spectrums
end
;
# test
