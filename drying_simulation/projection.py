"""Project supported OpenMM parameters without refitting or cutting interactions.

Adapted from preserved source 042. Geometry/whole-molecule checks belong to the
caller; this layer additionally rejects every interaction crossing the deletion.
"""
from numbers import Integral
import openmm as mm


def checked_indices(values, count):
    indices = list(values)
    if (not indices or any(isinstance(i, bool) or not isinstance(i, Integral)
                           or i < 0 or i >= count for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('Invalid, duplicate, empty or out-of-range atom index map')
    return [int(i) for i in indices]


def project_system(source, keep):
    """Copy supported force parameters onto the supplied ordered atom subset."""
    count = source.getNumParticles()
    keep = checked_indices(keep, count)
    index = {old: new for new, old in enumerate(keep)}
    if any(source.isVirtualSite(i) for i in range(count)):
        raise ValueError('Virtual sites unsupported')
    child = mm.System()
    child.setDefaultPeriodicBoxVectors(*source.getDefaultPeriodicBoxVectors())
    for i in keep:
        child.addParticle(source.getParticleMass(i))

    def mapped(ids):
        if any(i < 0 or i >= count for i in ids):
            raise ValueError('Interaction has invalid atom index')
        present = [i in index for i in ids]
        if any(present) and not all(present):
            raise ValueError('Deletion cuts an interaction or molecule')
        return [index[i] for i in ids] if all(present) else None

    for j in range(source.getNumConstraints()):
        a, b, distance = source.getConstraintParameters(j)
        ids = mapped([a, b])
        if ids is not None:
            child.addConstraint(*ids, distance)
    for force in source.getForces():
        if isinstance(force, mm.NonbondedForce):
            if force.getNumParticles() != count:
                raise ValueError('Nonbonded particle count differs from System')
            if (force.getNumGlobalParameters() or force.getNumParticleParameterOffsets()
                    or force.getNumExceptionParameterOffsets()):
                raise ValueError('Nonbonded parameter offsets unsupported')
            copied = mm.NonbondedForce()
            for setting in ['NonbondedMethod', 'CutoffDistance', 'ReactionFieldDielectric',
                            'UseSwitchingFunction', 'SwitchingDistance', 'EwaldErrorTolerance',
                            'UseDispersionCorrection', 'ExceptionsUsePeriodicBoundaryConditions',
                            'ReciprocalSpaceForceGroup', 'IncludeDirectSpace']:
                getattr(copied, 'set' + setting)(getattr(force, 'get' + setting)())
            copied.setPMEParameters(*force.getPMEParameters())
            copied.setLJPMEParameters(*force.getLJPMEParameters())
            for i in keep:
                copied.addParticle(*force.getParticleParameters(i))
            for j in range(force.getNumExceptions()):
                a, b, *parameters = force.getExceptionParameters(j)
                ids = mapped([a, b])
                if ids is not None:
                    copied.addException(*ids, *parameters)
        elif isinstance(force, mm.CMMotionRemover):
            copied = mm.CMMotionRemover(force.getFrequency())
        elif isinstance(force, (mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce)):
            copied = type(force)()
            copied.setUsesPeriodicBoundaryConditions(force.usesPeriodicBoundaryConditions())
            term, atom_count = {mm.HarmonicBondForce: ('Bond', 2),
                                mm.HarmonicAngleForce: ('Angle', 3),
                                mm.PeriodicTorsionForce: ('Torsion', 4)}[type(force)]
            for j in range(getattr(force, 'getNum' + term + 's')()):
                values = getattr(force, 'get' + term + 'Parameters')(j)
                ids = mapped(values[:atom_count])
                if ids is not None:
                    getattr(copied, 'add' + term)(*ids, *values[atom_count:])
        else:
            raise ValueError('Unsupported force ' + type(force).__name__)
        copied.setName(force.getName())
        copied.setForceGroup(force.getForceGroup())
        child.addForce(copied)
    return child
