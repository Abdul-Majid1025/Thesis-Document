subroutine vumat(nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, stepTime, totalTime, dt, cmname, coordMp, &
    charLength, props, density, strainInc, relSpinInc, tempOld, stretchOld, defgradOld, fieldOld, stressOld, stateOld, &
    enerInternOld, enerInelasOld, tempNew, stretchNew, defgradNew, fieldNew, stressNew, stateNew, enerInternNew, &
    enerInelasNew)

    implicit none

    integer :: nblock, ndir, nshr
    integer :: nstatev, nfieldv, nprops
    integer :: lanneal
    real*8 :: stepTime, totalTime, dt
    character*80 :: cmname
    real*8 :: coordMp(nblock, *), charLength(nblock)
    real*8 :: props(nprops), density(nblock)
    real*8 :: strainInc(nblock, *), relSpinInc(nblock, *)
    real*8 :: tempOld(nblock), tempNew(nblock)
    real*8 :: stretchOld(nblock, *), stretchNew(nblock, *)
    real*8 :: defgradOld(nblock, *), defgradNew(nblock, *)
    real*8 :: fieldOld(nblock, *), fieldNew(nblock, *)
    real*8 :: stressOld(nblock, *), stressNew(nblock, *)
    real*8 :: stateOld(nblock, *), stateNew(nblock, *)
    real*8 :: enerInternOld(nblock), enerInternNew(nblock)
    real*8 :: enerInelasOld(nblock), enerInelasNew(nblock)

    call ViscoelasticMaterialCPU(nblock, nprops, dt, props, strainInc, stressOld, stressNew, stateOld, stateNew, &
        enerInternOld, enerInternNew, enerInelasOld, enerInelasNew)

    return
end subroutine vumat

subroutine ViscoelasticMaterialCPU(nblock, nprops, dt, props, strainInc, stressOld, stressNew, stateOld, stateNew, &
    enerInternOld, enerInternNew, enerInelasOld, enerInelasNew)

    implicit none

    integer, parameter :: NPRONY = 2
    integer :: nblock, nprops
    integer :: i, k, j
    real*8 :: dt
    real*8 :: props(nprops)
    real*8 :: strainInc(nblock, *)
    real*8 :: stressOld(nblock, *)
    real*8 :: stressNew(nblock, *)
    real*8 :: stateOld(nblock, *)
    real*8 :: stateNew(nblock, *)
    real*8 :: enerInternOld(nblock), enerInternNew(nblock)
    real*8 :: enerInelasOld(nblock), enerInelasNew(nblock)
    real*8 :: start_time, end_time, call_time
    real*8, save :: total_cpu_time = 0.d0
    integer, save :: call_count = 0
    real*8 :: E_inf, nu_inf, G_inf, K_inf
    real*8 :: gP(NPRONY), tauP(NPRONY), G0, Gi(NPRONY)
    real*8 :: sumG
    real*8 :: trace, devStrainInc(6)
    real*8 :: rmult(6)
    real*8 :: ratio, expTerm, coeff
    real*8 :: h_old, h_new
    real*8 :: dS(6), dSvisc(6)
    real*8 :: dp
    real*8 :: sEnerInc

    data rmult/2.d0, 2.d0, 2.d0, 2.d0, 2.d0, 2.d0/

    call cpu_time(start_time)

    E_inf = props(1)
    nu_inf = props(2)

    do k = 1, NPRONY
        gP(k) = props(3 + 2 * (k - 1))
        tauP(k) = props(4 + 2 * (k - 1))
    end do

    G_inf = E_inf / (2.d0 * (1.d0 + nu_inf))
    K_inf = E_inf / (3.d0 * (1.d0 - 2.d0 * nu_inf))

    sumG = 0.d0

    do k = 1, NPRONY
        sumG = sumG + gP(k)
    end do

    G0 = G_inf / (1.d0 - sumG)

    do k = 1, NPRONY
        Gi(k) = gP(k) * G0
    end do

    do i = 1, nblock
        trace = strainInc(i, 1) + strainInc(i, 2) + strainInc(i, 3)

        devStrainInc(1) = strainInc(i, 1) - trace / 3.d0
        devStrainInc(2) = strainInc(i, 2) - trace / 3.d0
        devStrainInc(3) = strainInc(i, 3) - trace / 3.d0
        devStrainInc(4) = strainInc(i, 4)
        devStrainInc(5) = strainInc(i, 5)
        devStrainInc(6) = strainInc(i, 6)

        do j = 1, 6
            dSvisc(j) = 0.d0
        end do

        do k = 1, NPRONY
            if (dt > 0.d0) then
                ratio = dt / tauP(k)
                expTerm = exp(-ratio)

                if (ratio > 1.d-6) then
                    coeff = (tauP(k) / dt) * (1.d0 - expTerm)
                else
                    coeff = 1.d0 - ratio / 2.d0 + ratio * ratio / 6.d0
                end if
            else
                expTerm = 1.d0
                coeff = 1.d0
            end if

            do j = 1, 6
                h_old = stateOld(i, 6 * (k - 1) + j)

                h_new = expTerm * h_old + rmult(j) * Gi(k) * coeff * devStrainInc(j)

                stateNew(i, 6 * (k - 1) + j) = h_new

                dSvisc(j) = dSvisc(j) + (h_new - h_old)
            end do
        end do

        do j = 1, 6
            dS(j) = rmult(j) * G_inf * devStrainInc(j) + dSvisc(j)
        end do

        dp = K_inf * trace

        stressNew(i, 1) = stressOld(i, 1) + dS(1) + dp
        stressNew(i, 2) = stressOld(i, 2) + dS(2) + dp
        stressNew(i, 3) = stressOld(i, 3) + dS(3) + dp
        stressNew(i, 4) = stressOld(i, 4) + dS(4)
        stressNew(i, 5) = stressOld(i, 5) + dS(5)
        stressNew(i, 6) = stressOld(i, 6) + dS(6)

        sEnerInc = 0.d0

        do j = 1, 3
            sEnerInc = sEnerInc + 0.5d0 * (stressOld(i, j) + stressNew(i, j)) * strainInc(i, j)
        end do

        do j = 4, 6
            sEnerInc = sEnerInc + 0.5d0 * (stressOld(i, j) + stressNew(i, j)) * strainInc(i, j)
        end do

        enerInternNew(i) = enerInternOld(i) + sEnerInc
        enerInelasNew(i) = enerInelasOld(i)
    end do

    call cpu_time(end_time)

    call_time = end_time - start_time
    total_cpu_time = total_cpu_time + call_time
    call_count = call_count + 1

    write (*, '(A,I8,A,F12.6,A,F12.6,A)') 'ViscoelasticMaterialCPU call ', call_count, ': time = ', call_time, &
        ' s, total = ', total_cpu_time, ' s'

    return
end subroutine ViscoelasticMaterialCPU
