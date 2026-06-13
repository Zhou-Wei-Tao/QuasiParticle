function _probe_phase(ik, r, kgrid, sign)
    k = _qp_momentum_tuple(ik, kgrid)
    phase = sum(k[a] * r[a] / kgrid[a] for a in eachindex(kgrid))
    return exp(sign * 2pi * 1im * phase)
end

function _probe_det(matrix)
    n = size(matrix, 1)
    return n == 0 ? one(eltype(matrix)) : det(matrix)
end

function _probe_electron_element(op, ik, μ, Umesh, kgrid)
    dim = length(kgrid)
    r = op.r isa Tuple ? op.r : Tuple(op.r)
    sub = op.sub
    if length(r) != dim || !(sub isa Integer) || sub < 1 || sub > size(Umesh, 3)
        error("Each electron probe operator must provide valid fields (r, sub).")
    end
    return _probe_phase(ik, r, kgrid, -1) * conj(Umesh[2,ik+1,sub,μ])
end

function _probe_hole_element(op, ik, Umesh, kgrid)
    dim = length(kgrid)
    r = op.r isa Tuple ? op.r : Tuple(op.r)
    sub = op.sub
    if length(r) != dim || !(sub isa Integer) || sub < 1 || sub > size(Umesh, 3)
        error("Each hole probe operator must provide valid fields (r, sub).")
    end
    return _probe_phase(ik, r, kgrid, +1) * Umesh[1,ik+1,sub,1]
end

"""
    probe(table, Umesh; holes, electrons, dim, kgrid)

Project an ordered real-space composite probe operator into the canonical
many-body basis stored in `table`. The return value is a vector whose `idx`-th
entry is the coefficient of the `idx`-th basis state.

Each item in `holes` or `electrons` is a named tuple `(r=(...), sub=n)`, where
`r` is the unit-cell position and `sub` is the sublattice/orbital index. The order
inside `holes` and `electrons` is the operator order. The function uses
determinants to include the fermionic signs needed to map that operator order to
the canonical order used by `table`.

Examples in one dimension with two sublattices `A=1`, `B=2`:

```julia
A = 1; B = 2

# Single spin-down electron on sublattice A.
p = probe(table, Umesh;
          holes=[],
          electrons=[(r=(0,), sub=A)],
          dim=1, kgrid=(Nb,))

# Same-cell magnon summed over A and B.
p = probe(table, Umesh; holes=[(r=(0,), sub=A)], electrons=[(r=(0,), sub=A)], dim=1, kgrid=(Nb,)) +
    probe(table, Umesh; holes=[(r=(0,), sub=B)], electrons=[(r=(0,), sub=B)], dim=1, kgrid=(Nb,))

# UDD spin polaron: c†_{A↓} c†_{B↓} c_{A↑}.
p = probe(table, Umesh;
          holes=[(r=(0,), sub=A)],
          electrons=[(r=(0,), sub=A), (r=(0,), sub=B)],
          dim=1, kgrid=(Nb,))
```
"""
function probe(table, Umesh; holes, electrons, dim, kgrid)
    kgrid = _qp_check_kgrid(dim, kgrid)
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
                electrons[row], basis_electrons[col], basis_bands[col], Umesh, kgrid
            )
        end

        hole_matrix = Matrix{ComplexF64}(undef, nh, nh)
        for row = 1:nh, col = 1:nh
            hole_matrix[row,col] = _probe_hole_element(
                holes[row], basis_holes[col], Umesh, kgrid
            )
        end

        probe_vector[idx] = _probe_det(electron_matrix) * _probe_det(hole_matrix)
    end

    return probe_vector
end

"""
    spectral_function(result, omegalims, probe_vector; kgrid, eta=0.01)

Compute the spectral function from quasiparticle eigenstates and a probe
coefficient vector.

For a single total momentum, `result` is the named tuple returned by
`quasiparticle()` with fields `(values, vectors, table)`, and `probe_vector` is
usually produced by

    p = probe(result.table, Umesh; holes=..., electrons=..., dim=dim, kgrid=kgrid)

For multiple total momenta, `result` has fields `(q, values, vectors, table)`,
and `probe_vector` should be a collection of probe vectors with the same shape
or length as `result.values`.

The momentum-sum normalization is included internally as
`1 / prod(kgrid)^(ne + nh - 1)`, where `ne` and `nh` are inferred from
`result.table`.
"""
function spectral_function(result::NamedTuple{(:values, :vectors, :table)}, omegalims, probe_vector; kgrid, eta=0.01)
    if length(probe_vector) != length(result.table)
        error("length(probe_vector) must be equal to length(result.table).")
    end

    # Momentum-sum normalization for a probe with nh holes and ne electrons.
    basis = first(keys(result.table))
    nh = length(basis[1])
    ne = length(basis[2])
    prefactor = 1 / prod(kgrid)^(nh + ne - 1)
    spectra = zeros(Float64, length(omegalims))

    for (i, omega) in enumerate(omegalims)
        rgf = 0.0 + 0.0im
        for m in eachindex(result.values)
            state = result.vectors[:,m]
            amplitude = sum(probe_vector[c] * state[c] for c in eachindex(probe_vector))
            rgf += prefactor * abs2(amplitude) / (omega - result.values[m] + 1im * eta)
        end
        spectra[i] = -imag(rgf) / π
    end

    return spectra
end

function spectral_function(result::NamedTuple{(:q, :values, :vectors, :table)}, omegalims, probe_vectors; kgrid, eta=0.01)
    if length(probe_vectors) != length(result.values)
        error("length(probe_vectors) must be equal to length(result.values).")
    end

    probes = size(probe_vectors) == size(result.values) ? probe_vectors : reshape(collect(probe_vectors), size(result.values))
    spectra = zeros(Float64, size(result.values)..., length(omegalims))

    for I in CartesianIndices(result.values)
        single_result = (values=result.values[I], vectors=result.vectors[I], table=result.table[I])
        spectra[Tuple(I)..., :] = spectral_function(single_result, omegalims, probes[I]; kgrid=kgrid, eta=eta)
    end

    return spectra
end
