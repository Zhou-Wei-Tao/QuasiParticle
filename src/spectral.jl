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

function _spectral_function_multi(result, omegalims, probe_vectors; Nk, eta=0.01)
    if length(probe_vectors) != length(result.values)
        error("length(probe_vectors) must be equal to length(result.values).")
    end

    probes = size(probe_vectors) == size(result.values) ? probe_vectors : reshape(collect(probe_vectors), size(result.values))
    spectra = zeros(Float64, size(result.values)..., length(omegalims))

    for I in CartesianIndices(result.values)
        single_result = (values=result.values[I], vectors=result.vectors[I], table=result.table[I])
        spectra[Tuple(I)..., :] = _spectral_function_single(single_result, omegalims, probes[I]; Nk=Nk, eta=eta)
    end

    return spectra
end

"""
    spectral_function(result, omegalims, probe_vector; Nk, eta=0.01)
    spectral_function(results, omegalims, probe_vectors; Nk, eta=0.01)

Compute the spectral function from quasiparticle eigenvalues/eigenvectors and a
probe coefficient vector. For multi-momentum results returned by
`quasiparticle()`, `probe_vector` should be a collection of probe vectors with
the same shape or length as `result.values`.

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
    is_multi_result = :Q in keys(result) &&
                      result.values isa AbstractArray &&
                      !isempty(result.values) &&
                      first(result.values) isa AbstractVector
    if is_multi_result
        return _spectral_function_multi(result, omegalims, probe_vector; Nk=Nk, eta=eta)
    end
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

