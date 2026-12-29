/* Genuine C11 client. Engineering fixtures, not reference runtime parameters. */
#include "joltc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(JPH_MuscleTreeNode) == 100, "node size");
_Static_assert(sizeof(JPH_MuscleTreeDrive) == 52, "drive size");
_Static_assert(sizeof(JPH_MuscleTreeParameters) == 44, "parameter size");
_Static_assert(sizeof(JPH_MuscleTreeState) == 24, "state size");
_Static_assert(sizeof(JPH_MuscleTreeOutput) == 36, "output size");
_Static_assert(offsetof(JPH_MuscleTreeNode, parentFrame) == 28, "node parent frame");
_Static_assert(offsetof(JPH_MuscleTreeNode, childFrame) == 64, "node child frame");
_Static_assert(offsetof(JPH_MuscleTreeDrive, mode) == 40, "drive mode");
_Static_assert(offsetof(JPH_MuscleTreeParameters, useRdr2Lazy) == 40, "lazy flag");
_Static_assert(offsetof(JPH_MuscleTreeState, status) == 16, "state status");
_Static_assert(offsetof(JPH_MuscleTreeOutput, deltaAngular) == 24, "angular delta");
static unsigned checks;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } ++checks; } while (0)
static bool JPH_API_CALL assertion(const char *expr, const char *message, const char *file, uint32_t line)
{
    fprintf(stderr, "JOLT ASSERT %s:%u %s %s\n", file, line, expr, message ? message : "");
    abort();
}
typedef struct Fixture {
    JPH_PhysicsSystem *world;
    JPH_BodyInterface *bodies;
    JPH_BodyID ids[3];
    JPH_MuscleTreeParameters parameters;
    JPH_MuscleTreeNode nodes[3];
    JPH_MuscleTreeDrive drives[3];
    JPH_MuscleTreeConstraint *tree;
} Fixture;
static JPH_MuscleTreeConstraint *create(Fixture *f)
{
    return JPH_MuscleTreeConstraint_Create(f->world, 2, &f->parameters, f->nodes, f->drives, 3);
}
static Fixture fixture(void)
{
    Fixture f = {0};
    JPH_PhysicsSystemSettings s = {0};
    s.maxBodies = 32; s.maxBodyPairs = 64; s.maxContactConstraints = 64;
    s.broadPhaseLayerInterface = JPH_BroadPhaseLayerInterfaceTable_Create(1, 1);
    JPH_BroadPhaseLayerInterfaceTable_MapObjectToBroadPhaseLayer(s.broadPhaseLayerInterface, 0, 0);
    s.objectLayerPairFilter = JPH_ObjectLayerPairFilterTable_Create(1);
    /* No collision pairs: isolate muscle execution, not contact behavior. */
    s.objectVsBroadPhaseLayerFilter = JPH_ObjectVsBroadPhaseLayerFilterTable_Create(
        s.broadPhaseLayerInterface, 1, s.objectLayerPairFilter, 1);
    f.world = JPH_PhysicsSystem_Create(&s);
    CHECK(f.world);
    f.bodies = JPH_PhysicsSystem_GetBodyInterface(f.world);
    JPH_Vec3 zero = {0}, half = {.1f, .2f, .3f};
    JPH_RVec3 position = {0}; JPH_Quat rotation = {0, 0, 0, 1};
    JPH_PhysicsSystem_SetGravity(f.world, &zero);
    JPH_Shape *shape = (JPH_Shape *)JPH_BoxShape_Create(&half, .01f);
    CHECK(shape);
    for (unsigned k = 0; k < 3; ++k) {
        JPH_BodyCreationSettings *bs = JPH_BodyCreationSettings_Create3(shape, &position, &rotation, JPH_MotionType_Dynamic, 0);
        JPH_BodyCreationSettings_SetLinearDamping(bs, 0);
        JPH_BodyCreationSettings_SetAngularDamping(bs, 0);
        JPH_BodyCreationSettings_SetAllowSleeping(bs, false);
        f.ids[k] = JPH_BodyInterface_CreateAndAddBody(f.bodies, bs, JPH_Activation_Activate);
        CHECK(f.ids[k] != UINT32_MAX);
        JPH_BodyCreationSettings_Destroy(bs);
        f.nodes[k].bodyID = f.ids[k]; f.nodes[k].parent = 0;
        f.nodes[k].kind = k == 0 ? 0 : (k == 1 ? 1 : 2);
        f.nodes[k].order = k;
        for (unsigned c = 0; c < 3; ++c) {
            JPH_Vec3 axis = {c == 0, c == 1, c == 2};
            f.nodes[k].parentFrame[c] = axis; f.nodes[k].childFrame[c] = axis;
        }
        f.drives[k].enabled = k != 0;
        f.drives[k].target.x = .1f;
        f.drives[k].strength = 100; f.drives[k].damping = 20;
        f.drives[k].swingBaseBudget = 100; f.drives[k].twistBaseBudget = 100;
        f.drives[k].cap = 1000;
        f.drives[k].budgetBlend = 0;
    }
    JPH_Shape_Destroy(shape);
    f.parameters = (JPH_MuscleTreeParameters){0, 1.e-7f, 3, 3, 0, .01f, 1.e-8f, 1.e-8f, 1.e-5f, 1.e-8f, 0};
    return f;
}
static void destroy(Fixture *f)
{
    if (f->tree) {
        JPH_PhysicsSystem_RemoveConstraint(f->world, JPH_MuscleTreeConstraint_AsConstraint(f->tree));
        JPH_MuscleTreeConstraint_Destroy(f->tree);
    }
    for (unsigned k = 0; k < 3; ++k) JPH_BodyInterface_RemoveAndDestroyBody(f->bodies, f->ids[k]);
    JPH_PhysicsSystem_Destroy(f->world);
}
static void layout_and_null(void)
{
    uint32_t sizes[] = {2, 100, 52, 44, 24, 36};
    CHECK(JPH_MuscleTreeConstraint_CheckABI(2, 100, 52, 44, 24, 36) == 1);
    for (unsigned k = 0; k < 6; ++k) {
        ++sizes[k];
        CHECK(!JPH_MuscleTreeConstraint_CheckABI(sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5]));
        --sizes[k];
    }
    JPH_MuscleTreeState state; JPH_MuscleTreeOutput output[3];
    CHECK(!JPH_MuscleTreeConstraint_AsConstraint(NULL));
    CHECK(!JPH_MuscleTreeConstraint_GetState(NULL, &state));
    CHECK(!JPH_MuscleTreeConstraint_GetOutput(NULL, output, 3));
    CHECK(!JPH_MuscleTreeConstraint_Submit(NULL, NULL, 0, 1));
    CHECK(!JPH_MuscleTreeConstraint_Create(NULL, 2, NULL, NULL, NULL, 0));
    JPH_MuscleTreeConstraint_Destroy(NULL);
    puts("PASS C11 layout, version and null contracts");
}
static void invalid_creation(void)
{
    Fixture f = fixture();
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 1, &f.parameters, f.nodes, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 3, &f.parameters, f.nodes, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 2, NULL, f.nodes, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 2, &f.parameters, NULL, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 2, &f.parameters, f.nodes, NULL, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 2, &f.parameters, f.nodes, f.drives, 0));
#define BAD(field, value) do { Fixture good = f; f.field = (value); CHECK(!create(&f)); f = good; } while (0)
    BAD(nodes[1].kind, 3); BAD(nodes[1].parent, 3); BAD(nodes[1].parent, 1);
    BAD(nodes[1].order, 3); BAD(nodes[1].order, 0); BAD(nodes[0].order, 1);
    BAD(nodes[1].bodyID, UINT32_MAX); BAD(nodes[1].bodyID, f.ids[0]);
    BAD(nodes[1].childFrame[0].x, 2); BAD(nodes[1].parentFrame[1].y, NAN);
    BAD(nodes[1].childAnchor.x, NAN); BAD(nodes[1].kind, 0);
    BAD(drives[0].enabled, 1); BAD(drives[2].enabled, 2); BAD(drives[2].unlimitedTwist, 2);
    BAD(drives[1].strength, NAN); BAD(drives[1].damping, -1); BAD(drives[1].target.x, NAN);
    BAD(drives[1].blend, -1); BAD(drives[1].blend, 1.01f);
    BAD(drives[1].budgetBlend, -1); BAD(drives[1].budgetBlend, 1.01f); BAD(drives[1].cap, -1);
    BAD(parameters.useRdr2Lazy, 1); BAD(parameters.useRdr2Lazy, 2);
    BAD(parameters.budgetDenominatorFloor, 0); BAD(parameters.swingSingularFloor, 0);
    BAD(parameters.ldlTraceFloor, NAN); BAD(parameters.ballArmDivisor, 0);
#undef BAD
    JPH_BodyInterface_RemoveBody(f.bodies, f.ids[2]);
    CHECK(!create(&f));
    JPH_BodyInterface_AddBody(f.bodies, f.ids[2], JPH_Activation_Activate);
    JPH_BodyID stale = f.ids[2];
    JPH_BodyInterface_RemoveAndDestroyBody(f.bodies, stale);
    /* Keep the stale ID within allocated bounds, not an arbitrary out-of-range ID. */
    CHECK(!create(&f));
    JPH_BodyInterface_RemoveAndDestroyBody(f.bodies, f.ids[0]);
    JPH_BodyInterface_RemoveAndDestroyBody(f.bodies, f.ids[1]);
    JPH_PhysicsSystem_Destroy(f.world);
    puts("PASS rejected creation and failed-construction cleanup");
}
static void near_vec(JPH_Vec3 a, JPH_Vec3 b)
{
    CHECK(isfinite(a.x) && isfinite(a.y) && isfinite(a.z));
    CHECK(fabsf(a.x-b.x) < 1.e-6f && fabsf(a.y-b.y) < 1.e-6f && fabsf(a.z-b.z) < 1.e-6f);
}
static void execution(JPH_JobSystem *jobs)
{
    Fixture a = fixture(), b = fixture();
    a.tree = create(&a); b.tree = create(&b); CHECK(a.tree && b.tree);
    CHECK(JPH_MuscleTreeConstraint_Submit(a.tree, a.drives, 3, 1));
    CHECK(JPH_MuscleTreeConstraint_Submit(b.tree, b.drives, 3, 1));
    JPH_MuscleTreeState state;
    JPH_MuscleTreeOutput ao[3], bo[3];
    CHECK(!JPH_MuscleTreeConstraint_GetState(a.tree, NULL));
    CHECK(!JPH_MuscleTreeConstraint_GetOutput(a.tree, NULL, 3));
    CHECK(!JPH_MuscleTreeConstraint_GetOutput(a.tree, ao, 2));
    CHECK(!JPH_MuscleTreeConstraint_Submit(a.tree, NULL, 3, 2));
    CHECK(!JPH_MuscleTreeConstraint_Submit(a.tree, a.drives, 2, 2));
    CHECK(!JPH_MuscleTreeConstraint_Submit(a.tree, a.drives, 3, 1));
    /* Fail late, after staging root and first child have already been overwritten. */
    JPH_MuscleTreeDrive bad[3]; memcpy(bad, a.drives, sizeof bad);
    bad[1].target.x = -.7f; bad[1].blend = .75f; bad[2].enabled = 2;
    CHECK(!JPH_MuscleTreeConstraint_Submit(a.tree, bad, 3, 2));
    bad[2].enabled = 1; bad[2].strength = NAN;
    CHECK(!JPH_MuscleTreeConstraint_Submit(a.tree, bad, 3, 2));
    bad[2].strength = 100; bad[0].enabled = 1;
    CHECK(!JPH_MuscleTreeConstraint_Submit(a.tree, bad, 3, 2));
    CHECK(JPH_MuscleTreeConstraint_GetState(a.tree, &state));
    CHECK(state.submittedVersion == 1 && state.appliedVersion == 0 && state.nodeCount == 3);
    JPH_PhysicsSystem_AddConstraint(a.world, JPH_MuscleTreeConstraint_AsConstraint(a.tree));
    JPH_PhysicsSystem_AddConstraint(b.world, JPH_MuscleTreeConstraint_AsConstraint(b.tree));
    /* Corrupt caller arrays after copying; native topology/frames/drives must survive. */
    memset(a.nodes, 0xff, sizeof a.nodes); memset(a.drives, 0xff, sizeof a.drives);
    for (unsigned step = 0; step < 8; ++step) {
        for (unsigned k = 0; k < 3; ++k) {
            JPH_BodyInterface_ActivateBody(a.bodies, a.ids[k]);
            JPH_BodyInterface_ActivateBody(b.bodies, b.ids[k]);
        }
        CHECK(JPH_PhysicsSystem_Update(a.world, .01f, 1, jobs) == JPH_PhysicsUpdateError_None);
        CHECK(JPH_PhysicsSystem_Update(b.world, .01f, 1, jobs) == JPH_PhysicsUpdateError_None);
        CHECK(JPH_MuscleTreeConstraint_GetState(a.tree, &state));
        CHECK(state.submittedVersion == 1 && state.appliedVersion == 1 && state.status == 1);
        CHECK(JPH_MuscleTreeConstraint_GetOutput(a.tree, ao, 3));
        CHECK(JPH_MuscleTreeConstraint_GetOutput(b.tree, bo, 3));
        for (unsigned k = 0; k < 3; ++k) {
            near_vec(ao[k].jointTorque, bo[k].jointTorque);
            near_vec(ao[k].deltaLinear, bo[k].deltaLinear);
            near_vec(ao[k].deltaAngular, bo[k].deltaAngular);
            JPH_Vec3 av, bv;
            JPH_BodyInterface_GetAngularVelocity(a.bodies, a.ids[k], &av);
            JPH_BodyInterface_GetAngularVelocity(b.bodies, b.ids[k], &bv); near_vec(av, bv);
            JPH_BodyInterface_GetLinearVelocity(a.bodies, a.ids[k], &av);
            JPH_BodyInterface_GetLinearVelocity(b.bodies, b.ids[k], &bv); near_vec(av, bv);
        }
        if (!step) CHECK(fabsf(ao[1].jointTorque.y) > 0 && fabsf(ao[2].jointTorque.z) > 0);
    }
    /* A valid frame after rejected partial staging must still be accepted. */
    CHECK(JPH_MuscleTreeConstraint_Submit(a.tree, b.drives, 3, 2));
    CHECK(JPH_MuscleTreeConstraint_GetState(a.tree, &state) && state.submittedVersion == 2);
    /* Same tree coupling, different budget denominator: only budget blend differs. */
    JPH_MuscleTreeDrive split[3]; memcpy(split, b.drives, sizeof split);
    split[1].blend = .5f; split[1].budgetBlend = 0.f;
    split[1].swingBaseBudget = .01f; split[1].twistBaseBudget = .01f;
    CHECK(JPH_MuscleTreeConstraint_Submit(a.tree, split, 3, 3));
    split[1].budgetBlend = .9f;
    CHECK(JPH_MuscleTreeConstraint_Submit(b.tree, split, 3, 3));
    for (unsigned k = 0; k < 3; ++k) {
        JPH_BodyInterface_ActivateBody(a.bodies, a.ids[k]);
        JPH_BodyInterface_ActivateBody(b.bodies, b.ids[k]);
    }
    CHECK(JPH_PhysicsSystem_Update(a.world, .01f, 1, jobs) == JPH_PhysicsUpdateError_None);
    CHECK(JPH_PhysicsSystem_Update(b.world, .01f, 1, jobs) == JPH_PhysicsUpdateError_None);
    CHECK(JPH_MuscleTreeConstraint_GetOutput(a.tree, ao, 3));
    CHECK(JPH_MuscleTreeConstraint_GetOutput(b.tree, bo, 3));
    CHECK(fabsf(bo[1].jointTorque.y) > fabsf(ao[1].jointTorque.y) + 1.e-4f);
    destroy(&a); destroy(&b);
    puts("PASS real Update, copied inputs, rejected-frame equivalence and owner lifecycle");
}
int main(void)
{
    layout_and_null();
    CHECK(JPH_Init()); JPH_SetAssertFailureHandler(assertion);
    JobSystemThreadPoolConfig config = {JPH_MAX_PHYSICS_JOBS, JPH_MAX_PHYSICS_BARRIERS, 1};
    JPH_JobSystem *jobs = JPH_JobSystemThreadPool_Create(&config); CHECK(jobs);
    invalid_creation(); execution(jobs);
    JPH_JobSystem_Destroy(jobs); JPH_Shutdown();
    printf("PASS %u C ABI checks\n", checks);
    return 0;
}
