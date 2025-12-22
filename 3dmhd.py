# reproduce MHD turbulence Politano
# 3D MHD 
# irksome for time
from firedrake import *
from firedrake.petsc import PETSc
print = PETSc.Sys.Print
import csv
import numpy as np
from mpi4py import MPI
from irksome import GaussLegendre, Dt, MeshConstant, TimeStepper

baseN = 4
stage = 2
butcher_tableau=GaussLegendre(stage)

dp={"partition": True, "overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}
mesh = PeriodicUnitCubeMesh(baseN, baseN, baseN, distribution_parameters=dp)
mesh.coordinates.dat.data[:] *= 2 * pi
(x, y, z0) = SpatialCoordinate(mesh)
# mesh.coordinates.dat.data[:, 0] -= L/2
# mesh.coordinates.dat.data[:, 1] -= L/2
# mesh.coordinates.dat.data[:, 2] -= L/2

Vg = VectorFunctionSpace(mesh, "CG", 1)
Vn = FunctionSpace(mesh, "DG", 0)
Vg_ = FunctionSpace(mesh, "CG", 1)
Vd = FunctionSpace(mesh, "RT", 1)
Vc = FunctionSpace(mesh, "N1curl", 1)

#u, P, w, j, E, H, B
Z = MixedFunctionSpace([Vc, Vg_, Vc, Vc, Vc, Vc, Vd])
z = Function(Z)
z_prev = Function(Z)
(u, P, w, j, E, H, B) = split(z)
(ut, Pt, wt, jt, Et, Ht, Bt) = split(TestFunction(Z))
(up, Pp, wp, jp, Ep, Hp, Bp) = split(z_prev)


c = Constant(1)
nu = Constant(0)
eta = Constant(0)

f = Function(Vg)
f.interpolate(Constant((0, 0, 0)))

t = Constant(0)
dt = Constant(0.01)
T = 0.6

# initial condition Politano-1995
u1 = -2 * sin(y)
u2 = 2 * sin(x)
u3 = 0
u_init = as_vector([u1, u2, 0])

B1 = 0.8 * ((-2) * sin(2*y) + sin(z0))
B2 = 0.8 * (2 * sin(x) + sin(z0))
B3 = 0.8 * (sin(x) + sin(y))
B_init = as_vector([B1, B2, B3])

z.sub(0).interpolate(u_init)
z.sub(6).interpolate(B_init)  # B component

(u_, P_, w_, j_, E_, H_, B_) = z.subfunctions
u_.rename("Velocity")
P_.rename("TotalPressure")
B_.rename("MagneticField")
j_.rename("Current")
pvd = VTKFile("output/orzag-Tang.pvd")
pvd.write(*z.subfunctions, time=float(t))


F = (
    inner(Dt(u), ut) * dx
    - inner(cross(u, w), ut) * dx
    + nu * inner(curl(u), curl(ut)) * dx
    + inner(grad(P), ut) * dx
    + c * inner(cross(H, j), ut) * dx
    + inner(u, grad(Pt)) * dx
    + inner(Dt(B), Bt) * dx
    + inner(curl(E), Bt) * dx
    - eta * inner(j, Et) * dx
    + inner(E, Et) * dx
    + inner(cross(u, H), Et) * dx
    + inner(w, wt) * dx
    - inner(curl(u), wt) * dx
    + inner(j, jt) * dx
    - inner(B, curl(jt)) * dx
    - inner(B, Ht) * dx
    + inner(H, Ht) * dx
)


lu = {
    "mat_type": "aij",
    "snes_type": "newtonls",
    "snes_monitor": None,
    "ksp_monitor": None,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}
ICNTL_14 = 5000
tele_reduc_fac = int(MPI.COMM_WORLD.size/4)
if tele_reduc_fac < 1:
    tele_reduc_fac = 1

star = {
    "snes_type": "newtonls",
    "snes_monitor": None,
    "ksp_monitor": None,
    "ksp_type": "fgmres",
    "ksp_converged_reason": None,
    "ksp_gmres_restart": 100,
    #"snes_rtol": 1.e-10,#
    #"snes_atol": 1.e-10,#
    "ksp_rtol": 1.e-8,
    "pc_type": "mg",
    "mg_levels": {
        "ksp_type": "chebyshev",
        "ksp_chebyshev_esteig": "0,0.25,0,1.2",
        #"ksp_chebyshev_esteig": "1.0,0.0,0,1.0",# Pablo
        #"ksp_chebyshev_kind": "opt_fourth",
        "ksp_convergence_test": "skip",
        "ksp_max_it": 2,
        "pc_type": "python",
        "pc_python_type": "firedrake.ASMStarPC",
        "pc_star_construct_dim": 0,
        "pc_star_backend_type": "tinyasm"
    },
    "mg_coarse": {
        "ksp_type": "preonly",
        "pc_type": "telescope",
        "pc_telescope_reduction_factor": tele_reduc_fac,
        "pc_telescope_subcomm_type": "contiguous",
        "telescope_pc_type": "lu",
        "telescope_pc_factor_mat_solver_type": "mumps",
        "telescope_pc_factor_mat_mumps_icntl_14": ICNTL_14,
    }
}


sp = star
dirichlet_ids = ("on_boundary",)
bcs = [DirichletBC(Z.sub(index), 0, subdomain) for index in range(len(Z)) for subdomain in dirichlet_ids]


def build_solver(F, u_sol, bcs, solver_parameters, options_prefix=None):
    problem = NonlinearVariationalProblem(F, u_sol, bcs=bcs)
    solver = NonlinearVariationalSolver(problem, solver_parameters=solver_parameters, options_prefix=options_prefix)
    return solver

time_stepper = TimeStepper(F, butcher_tableau, t, dt, z, solver_parameters = sp)

def compute_divB(B):
    return norm(div(B), 'L2')

def compute_energy(u, B):
    return assemble(inner(u, u) * dx + c * inner(B, B) * dx)

def compute_helicity_m(B):
     A = Function(Vc)
     v = TestFunction(Vc)
     F_curl  = inner(curl(A), curl(v)) * dx - inner(B, curl(v)) * dx
     sp = {  
            "ksp_type":"gmres",
            "pc_type": "ilu",
     }
     bcs = [DirichletBC(Vc, 0, "on_boundary")]
     solver = build_solver(F_curl, A, bcs, solver_parameters = sp, options_prefix="solver_curlcurl")
     solver.solve()
     return assemble(inner(A, B)*dx)

def compute_helicity_c(u, B):
     return assemble(inner(u, B)*dx)

def norm_inf(u):
    with u.dat.vec_ro as u_v:
        u_max = u_v.norm(PETSc.NormType.INFINITY)
    return u_max

def compute_ens(w, j):
    w_max=norm_inf(w)
    j_max=norm_inf(j)
    return w_max, j_max, float(w_max) + float(j_max) 


# Time stepping
data_filename = "output/data.csv"
fieldnames = ["t", "divB", "energy", "helicity_m", "helicity_c", "ens_total", "w_max", "j_max"]
if mesh.comm.rank == 0:
    with open(data_filename, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

divB = compute_divB(z.sub(6))
energy = compute_energy(z.sub(0), z.sub(6)) # u, B
helicity_m = compute_helicity_m(z.sub(6)) # B
helicity_c = compute_helicity_c(z.sub(0), z.sub(6)) # u, B
w_max, j_max, ens_total = compute_ens(z.sub(2), z.sub(3)) # w, j

if mesh.comm.rank == 0:
    row = {
        "t": float(t),
        "divB": float(divB),
        "energy": float(energy),
        "helicity_c": float(helicity_c),
        "helicity_m": float(helicity_m),
        "ens_total": float(ens_total),
        "w_max": float(w_max),
        "j_max": float(j_max),
    }
    with open(data_filename, "a", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


while (float(t) < float(T-dt) + 1.0e-10):
    t.assign(t+dt)    
    if mesh.comm.rank==0:
        print(f"Solving for t = {float(t):.4f} .. ", flush=True)
    # Solve for (u, p)
    time_stepper.advance()
    # Output
    divB = compute_divB(z.sub(6))
    energy = compute_energy(z.sub(0), z.sub(6)) # u, B
    helicity_m = compute_helicity_m(z.sub(6)) # B
    helicity_c = compute_helicity_c(z.sub(0), z.sub(6)) # u, B
    w_max, j_max, ens_total = compute_ens(z.sub(2), z.sub(3)) # w, j
    if mesh.comm.rank == 0:
        print(f"divB: {divB:.8f}, energy={energy}, helicity_m={helicity_m}, helicity_c={helicity_c}, ens_total={ens_total}")
        row = {
            "t": float(t),
            "divB": float(divB),
            "energy": float(energy),
            "helicity_c": float(helicity_c),
            "helicity_m": float(helicity_m),
            "ens_total": float(ens_total),
            "w_max": float(w_max),
            "j_max": float(j_max),
        }
        with open(data_filename, "a", newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)
            
    pvd.write(*z.subfunctions, time=float(t))
  
