subroutine vumat(nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, stepTime, totalTime, dt, cmname, coordMp, &
    charLength, props, density, strainInc, relSpinInc, tempOld, stretchOld, defgradOld, fieldOld, stressOld, stateOld, &
    enerInternOld, enerInelasOld, tempNew, stretchNew, defgradNew, fieldNew, stressNew, stateNew, enerInternNew, &
    enerInelasNew)

    use, intrinsic :: iso_c_binding, only: c_double, c_int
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
    real*8, save :: total_cpu_time = 0.d0
    real*8 :: start_time, end_time, call_time
    integer, save :: call_count = 0

    interface
        subroutine gpu_viscoelastic_material(nblock, nprops, dt, props, strainInc, stressOld, stressNew, stateOld, &
            stateNew, enerInternOld, enerInternNew, enerInelasOld, &
            enerInelasNew) bind(C, name="gpu_viscoelastic_material")

            use, intrinsic :: iso_c_binding, only: c_double, c_int

            integer(c_int), value :: nblock, nprops
            real(c_double), value :: dt
            real(c_double) :: props(*), strainInc(*)
            real(c_double) :: stressOld(*), stressNew(*)
            real(c_double) :: stateOld(*), stateNew(*)
            real(c_double) :: enerInternOld(*), enerInternNew(*)
            real(c_double) :: enerInelasOld(*), enerInelasNew(*)

        end subroutine gpu_viscoelastic_material
    end interface

    call cpu_time(start_time)

    call gpu_viscoelastic_material(nblock, nprops, dt, props, strainInc, stressOld, stressNew, stateOld, stateNew, &
        enerInternOld, enerInternNew, enerInelasOld, enerInelasNew)

    call cpu_time(end_time)

    call_time = end_time - start_time
    total_cpu_time = total_cpu_time + call_time
    call_count = call_count + 1

    write (*, '(A,I8,A,I8,A,F12.6,A,F12.6,A)') 'GPU VUMAT call ', call_count, ', nblock = ', nblock, ': time = ', &
        call_time, ' s, total = ', total_cpu_time, ' s'

    return
end subroutine vumat
