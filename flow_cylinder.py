from firedrake import *
from irksome import GaussLegendre, Dt, MeshConstant, TimeStepper

def scross(x, y):
    return x[0]*y[1] - x[1]*y[0]


def vcross(x, y):
    return as_vector([x[1]*y, -x[0]*y])


def scurl(x):
    return x[1].dx(0) - x[0].dx(1)


def vcurl(x):
    return as_vector([x.dx(1), -x.dx(0)])

def enstrophy(w):
    return assemble(0.5 * inner(w, w) * dx)

def energy(u):
    return assemble(0.5 * inner(u, u) * dx)


# Parameters
nu = Constant(1)

t = Constant(0)
dt = Constant(1/400)
T = 1.0


# Mesh and function space
nref = 2
base = Mesh("cylinder.msh")
mh = MeshHierarchy(base, nref)
mesh = mh[-1]
# one order higher
W = FunctionSpace(mesh, "CG", 1)          
V = FunctionSpace(mesh, "RT", 1)         
Q = FunctionSpace(mesh, "DG", 0)         
# (w, u, p) CG, Hdiv, L2
Z = MixedFunctionSpace([W, V, Q])          

# Manufactured solution for forcing term
x, y = SpatialCoordinate(mesh)

# Initial condition
z = Function(Z)
z_prev = Function(Z)
(w, u, p) = split(z)
(wt, ut, pt) = TestFunctions(Z)
(wp, up, pp) = split(z_prev)

#z_prev.sub(0).interpolate(scurl(u_init))
#z_prev.sub(1).interpolate(u_init)


u_avg = (u + up)/2
w_avg = (w + wp)/2
p_avg = (p + pp)/2

F = (
    # u
      inner((u - up)/dt, ut) * dx
    - inner(vcross(u_avg, w_avg), ut) * dx
    + nu * inner(vcurl(w_avg), ut) * dx
    - inner(p_avg, div(ut)) * dx
    # w
    + inner(w, wt) * dx 
    - inner(u, vcurl(wt)) * dx
    # p
    - inner(div(u), pt) * dx
)

lu = {
    "mat_type": "aij",
    "snes_type": "newtonls",
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}

sp = lu


# Boundary conditions
UU = 1.5 * sin(pi * t / 8)
y1 = 0.41
u_lid = as_vector([4 * UU * y * (y1 - y) / (y1**2), 0])

bcs = [DirichletBC(Z.sub(1), u_lid, (2,)),
       DirichletBC(Z.sub(1), Constant((0, 0)), (3, 4))
      
]

pb = NonlinearVariationalProblem(F, z, bcs)
time_stepper = NonlinearVariationalSolver(pb, solver_parameters = sp)

pvd = VTKFile("output/flow_cy_meevc.pvd")

w_, u_, p_ = z.subfunctions
pvd.write(w_, u_, p_, time=float(t))

# Time loop
while (float(t) < float(T-dt)+1.0e-10):
    t.assign(t+dt)
    time_stepper.solve() 
    #QoI
    (w, u, p) = z.subfunctions
    energy_ = energy(u)
    enstrophy_ = enstrophy(w)
    dofs = Z.dim()
    print(GREEN % f"t={float(t):.5f}, energy={energy_}, enstrophy={enstrophy_}, dofs={dofs}")
    pvd.write(w_, u_, p_, time=float(t))
    z_prev.assign(z)
