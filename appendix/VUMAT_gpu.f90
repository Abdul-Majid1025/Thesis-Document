
subroutine vumat( &
     nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, &
     stepTime, totalTime, dt, cmname, coordMp, charLength, &
     props, density, strainInc, relSpinInc, &
     tempOld, stretchOld, defgradOld, fieldOld, &
     stressOld, stateOld, enerInternOld, enerInelasOld, &
     tempNew, stretchNew, defgradNew, fieldNew, &
     stressNew, stateNew, enerInternNew, enerInelasNew )

use, intrinsic :: iso_c_binding, only : c_double, c_int

implicit none

integer :: nblock, ndir, nshr
integer :: nstatev, nfieldv, nprops
integer :: lanneal

real*8 :: stepTime, totalTime, dt
character*80 :: cmname

real*8 :: coordMp(nblock,*), charLength(nblock)
real*8 :: props(nprops), density(nblock)
real*8 :: strainInc(nblock,*), relSpinInc(nblock,*)
real*8 :: tempOld(nblock), tempNew(nblock)
real*8 :: stretchOld(nblock,*), stretchNew(nblock,*)
real*8 :: defgradOld(nblock,*), defgradNew(nblock,*)
real*8 :: fieldOld(nblock,*), fieldNew(nblock,*)
real*8 :: stressOld(nblock,*), stressNew(nblock,*)
real*8 :: stateOld(nblock,*), stateNew(nblock,*)
real*8 :: enerInternOld(nblock), enerInternNew(nblock)
real*8 :: enerInelasOld(nblock), enerInelasNew(nblock)

interface
   subroutine gpu_viscoelastic_material( &
        nblock, nprops, dt, props, density, strainInc, &
        stressOld, stressNew, stateOld, stateNew, &
        enerInternOld, enerInternNew, &
        enerInelasOld, enerInelasNew) &
        bind(C, name="gpu_viscoelastic_material")

      use, intrinsic :: iso_c_binding, only : c_double, c_int

      integer(c_int), value :: nblock, nprops
      real(c_double), value :: dt

      real(c_double) :: props(*), density(*), strainInc(*)
      real(c_double) :: stressOld(*), stressNew(*)
      real(c_double) :: stateOld(*), stateNew(*)
      real(c_double) :: enerInternOld(*), enerInternNew(*)
      real(c_double) :: enerInelasOld(*), enerInelasNew(*)

   end subroutine gpu_viscoelastic_material
end interface

call gpu_viscoelastic_material( &
     nblock, nprops, dt, props, density, strainInc, &
     stressOld, stressNew, stateOld, stateNew, &
     enerInternOld, enerInternNew, &
     enerInelasOld, enerInelasNew )

return
end subroutine vumat
