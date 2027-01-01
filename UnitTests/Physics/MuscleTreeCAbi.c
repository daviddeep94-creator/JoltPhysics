/* Genuine C11 client. Engineering fixtures, not reference runtime parameters. */
#include "joltc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(JPH_MuscleTreeNode) == 100, "node size");
_Static_assert(sizeof(JPH_MuscleSoftLimit) == 24, "soft limit size");
_Static_assert(sizeof(JPH_MuscleTreeDrive) == 140, "drive size");
_Static_assert(sizeof(JPH_MuscleTreeParameters) == 52, "parameter size");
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
    return JPH_MuscleTreeConstraint_Create(f->world, 4, &f->parameters, f->nodes, f->drives, 3);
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
    f.parameters = (JPH_MuscleTreeParameters){0, 1.e-7f, 3, 3, 0, .01f, 1.e-8f, 1.e-8f, 1.e-5f, 1.e-8f, 0, 3, 1.e-9f};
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
    uint32_t sizes[] = {4, 100, 140, 52, 24, 36};
    CHECK(JPH_MuscleTreeConstraint_CheckABI(4, 100, 140, 52, 24, 36) == 1);
    CHECK(!JPH_MuscleTreeConstraint_CheckABI(3, 100, 140, 52, 24, 36));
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
    CHECK(!JPH_MuscleTreeConstraint_Create(NULL, 4, NULL, NULL, NULL, 0));
    JPH_MuscleTreeConstraint_Destroy(NULL);
    puts("PASS C11 layout, version and null contracts");
}
static void invalid_creation(void)
{
    Fixture f = fixture();
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 1, &f.parameters, f.nodes, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 2, &f.parameters, f.nodes, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 3, &f.parameters, f.nodes, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 4, NULL, f.nodes, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 4, &f.parameters, NULL, f.drives, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 4, &f.parameters, f.nodes, NULL, 3));
    CHECK(!JPH_MuscleTreeConstraint_Create(f.world, 4, &f.parameters, f.nodes, f.drives, 0));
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
/* Runs against the actual DLL, not the C++ header-only mirror executable. */
static void delirium_connector(JPH_JobSystem *jobs)
{
    CHECK(JPH_DeliriumJoint_CheckABI(3, 100, 140, 52, 24, 36));
    CHECK(!JPH_DeliriumJoint_CheckABI(1, 100, 140, 52, 24, 36));
    CHECK(!JPH_DeliriumJoint_CheckABI(2, 100, 140, 52, 24, 36));
    CHECK(!JPH_DeliriumJoint_CheckABI(3, 100, 140, 52, 24, 35));
    CHECK(!JPH_DeliriumJoint_Update(NULL, .01f, jobs));
    JPH_DeliriumJoint_Destroy(NULL);
    for (unsigned kind = 1; kind <= 2; ++kind) {
        Fixture f = fixture(); f.nodes[1].kind = kind;
        f.parameters.authoredDriveCount = 2;
        JPH_Vec3 anchor = {0};
        CHECK(!JPH_DeliriumJoint_Create(f.world, 3, &f.parameters, f.nodes, f.drives, 3, &anchor, .1f));
        CHECK(!JPH_DeliriumJoint_Create(f.world, 1, &f.parameters, f.nodes, f.drives, 2, &anchor, .1f));
        CHECK(!JPH_DeliriumJoint_Create(f.world, 3, &f.parameters, f.nodes, f.drives, 2, &anchor, NAN));
        f.nodes[1].childFrame[0].x = 2;
        CHECK(!JPH_DeliriumJoint_Create(f.world, 3, &f.parameters, f.nodes, f.drives, 2, &anchor, .1f));
        f.nodes[1].childFrame[0].x = 1;
        JPH_DeliriumJoint *joint = JPH_DeliriumJoint_Create(f.world, 3, &f.parameters,
            f.nodes, f.drives, 2, &anchor, .1f);
        CHECK(joint);
        CHECK(!JPH_DeliriumJoint_Create(f.world, 3, &f.parameters, f.nodes, f.drives, 2, &anchor, .1f));
        CHECK(!JPH_DeliriumJoint_Submit(joint, f.drives, 1, 1));
        CHECK(JPH_DeliriumJoint_Submit(joint, f.drives, 2, 1));
        CHECK(!JPH_DeliriumJoint_Submit(joint, f.drives, 2, 1));
        JPH_MuscleTreeDrive bad[2]; memcpy(bad, f.drives, sizeof bad); bad[1].strength = NAN;
        CHECK(!JPH_DeliriumJoint_Submit(joint, bad, 2, 2));
        CHECK(!JPH_DeliriumJoint_Update(joint, NAN, jobs));
        CHECK(!JPH_DeliriumJoint_Update(joint, -1, jobs));
        CHECK(JPH_PhysicsSystem_Update(f.world, .01f, 2, jobs) != JPH_PhysicsUpdateError_None);
        JPH_MuscleTreeState state;
        JPH_MuscleTreeOutput output[2];
        for (unsigned step = 0; step < 60; ++step) {
            /* Exercise both explicit and ordinary world Update, exactly once. */
            if (step & 1) CHECK(JPH_DeliriumJoint_Update(joint, .01f, jobs));
            else CHECK(JPH_PhysicsSystem_Update(f.world, .01f, 1, jobs) == JPH_PhysicsUpdateError_None);
            CHECK(JPH_DeliriumJoint_GetState(joint, &state));
            CHECK(state.submittedVersion == 1 && state.appliedVersion == 1 && state.status == 1 && state.nodeCount == 2);
            CHECK(JPH_DeliriumJoint_GetOutput(joint, output, 2));
            for (unsigned k = 0; k < 2; ++k) {
                CHECK(isfinite(output[k].jointTorque.x) && isfinite(output[k].deltaAngular.z));
                JPH_Vec3 w; JPH_BodyInterface_GetAngularVelocity(f.bodies, f.ids[k], &w);
                CHECK(isfinite(w.x) && isfinite(w.y) && isfinite(w.z));
            }
        }
        CHECK(!JPH_DeliriumJoint_GetOutput(joint, output, 1));
        JPH_DeliriumJoint_Destroy(joint);
        CHECK(JPH_PhysicsSystem_Update(f.world, .01f, 2, jobs) == JPH_PhysicsUpdateError_None);
        destroy(&f);
    }
    puts("PASS DLL reference two-body connector lifecycle, rejection and real Update");
}
/* Explicit engineering caps below: 100 m/s, 100 rad/s, 1 m and 1 rad.
   They belong only to these C ABI fixtures, not reference runtime defaults. */
static void character_connectors(JPH_JobSystem *jobs)
{
    Fixture f=fixture();
    f.tree=create(&f); CHECK(f.tree);
    JPH_PhysicsSystem_AddConstraint(f.world,JPH_MuscleTreeConstraint_AsConstraint(f.tree));
    CHECK(JPH_DeliriumTree_EnableWithPushLimits(f.world,f.ids[0],.1f,100.f,100.f,1.f,1.f));
    CHECK(!JPH_DeliriumTree_EnableWithPushLimits(f.world,f.ids[0],.1f,100.f,100.f,1.f,1.f));
    const JPH_BodyLockInterface *locks=JPH_PhysicsSystem_GetBodyLockInterfaceNoLock(f.world);
    JPH_BodyLockMultiWrite *lock=JPH_BodyLockInterface_LockMultiWrite(locks,f.ids,3);
    JPH_Body *a=JPH_BodyLockMultiWrite_GetBody(lock,0);
    JPH_Body *b=JPH_BodyLockMultiWrite_GetBody(lock,1);
    JPH_Body *c=JPH_BodyLockMultiWrite_GetBody(lock,2);
    JPH_HingeConstraintSettings h; JPH_HingeConstraintSettings_Init(&h);
    JPH_SwingTwistConstraintSettings s; JPH_SwingTwistConstraintSettings_Init(&s);
    JPH_Constraint *hinge=JPH_DeliriumJoint_CreateHinge(&h,a,c);
    JPH_Constraint *ball=JPH_DeliriumJoint_CreateSwingTwist(&s,a,b);
    JPH_BodyLockMultiWrite_Destroy(lock);
    CHECK(hinge && ball);
    CHECK(JPH_Constraint_GetSubType(hinge)==JPH_ConstraintSubType_User2);
    CHECK(JPH_Constraint_GetSubType(ball)==JPH_ConstraintSubType_User2);
    JPH_PhysicsSystem_AddConstraint(f.world,hinge); JPH_PhysicsSystem_AddConstraint(f.world,ball);
    CHECK(!JPH_DeliriumTree_RegisterConnector(NULL,hinge));
    CHECK(!JPH_DeliriumTree_RegisterConnector(f.world,NULL));
    CHECK(JPH_DeliriumTree_RegisterConnector(f.world,hinge));
    CHECK(JPH_DeliriumTree_RegisterConnector(f.world,ball));
    CHECK(!JPH_DeliriumTree_RegisterConnector(f.world,hinge));
    CHECK(!JPH_DeliriumTree_RegisterConnector(f.world,ball));
    CHECK(JPH_MuscleTreeConstraint_Submit(f.tree,f.drives,3,1));
    for (unsigned step=0;step<60;++step) {
        CHECK(JPH_PhysicsSystem_Update(f.world,.01f,1,jobs)==JPH_PhysicsUpdateError_None);
        JPH_MuscleTreeState state; CHECK(JPH_MuscleTreeConstraint_GetState(f.tree,&state));
        CHECK(state.appliedVersion==1 && state.status==1);
    }
    JPH_DeliriumTree_UnregisterConnector(f.world,hinge);
    JPH_DeliriumTree_UnregisterConnector(f.world,ball);
    JPH_DeliriumTree_UnregisterConnector(f.world,ball); /* idempotent */
    JPH_PhysicsSystem_RemoveConstraint(f.world,hinge); JPH_PhysicsSystem_RemoveConstraint(f.world,ball);
    JPH_Constraint_Destroy(hinge); JPH_Constraint_Destroy(ball);
    destroy(&f);
    puts("PASS shared post-integration tree with both character connector types");
}
/* Force a shared hinge outside its limit. Unlike the lifecycle fixture above,
   this exercises articulated response scatter and nonzero position correction. */
static void shared_hinge_limit(JPH_JobSystem *jobs)
{
    Fixture f=fixture();
    for (unsigned k=0;k<3;++k) f.drives[k].enabled=0;
    f.drives[1].blend=.5f;
    f.nodes[1].childAnchor=(JPH_Vec3){.12f,.08f,0};
    f.tree=create(&f); CHECK(f.tree);
    JPH_PhysicsSystem_AddConstraint(f.world,JPH_MuscleTreeConstraint_AsConstraint(f.tree));
    CHECK(JPH_DeliriumTree_EnableWithPushLimits(f.world,f.ids[0],.1f,100.f,100.f,1.f,1.f));
    JPH_HingeConstraintSettings h; JPH_HingeConstraintSettings_Init(&h);
    h.space=JPH_ConstraintSpace_LocalToBodyCOM;
    h.hingeAxis1=h.hingeAxis2=(JPH_Vec3){0,0,1};
    h.normalAxis1=h.normalAxis2=(JPH_Vec3){1,0,0};
    h.limitsMin=-.1f; h.limitsMax=.1f;
    const JPH_BodyLockInterface *locks=JPH_PhysicsSystem_GetBodyLockInterfaceNoLock(f.world);
    JPH_BodyLockMultiWrite *lock=JPH_BodyLockInterface_LockMultiWrite(locks,f.ids,3);
    JPH_Constraint *joint=JPH_DeliriumJoint_CreateHinge(&h,
        JPH_BodyLockMultiWrite_GetBody(lock,0),JPH_BodyLockMultiWrite_GetBody(lock,2));
    JPH_SwingTwistConstraintSettings siblingSettings; JPH_SwingTwistConstraintSettings_Init(&siblingSettings);
    siblingSettings.space=JPH_ConstraintSpace_LocalToBodyCOM;
    siblingSettings.position2=(JPH_RVec3){.12f,.08f,0};
    JPH_Constraint *sibling=JPH_DeliriumJoint_CreateSwingTwist(&siblingSettings,
        JPH_BodyLockMultiWrite_GetBody(lock,0),JPH_BodyLockMultiWrite_GetBody(lock,1));
    JPH_BodyLockMultiWrite_Destroy(lock); CHECK(joint && sibling);
    JPH_PhysicsSystem_AddConstraint(f.world,joint);
    JPH_PhysicsSystem_AddConstraint(f.world,sibling);
    CHECK(JPH_DeliriumTree_RegisterConnector(f.world,joint));
    CHECK(JPH_DeliriumTree_RegisterConnector(f.world,sibling));
    JPH_Quat rotated={0,0,sinf(.25f),cosf(.25f)};
    JPH_BodyInterface_SetRotation(f.bodies,f.ids[2],&rotated,JPH_Activation_Activate);
    CHECK(JPH_PhysicsSystem_Update(f.world,.01f,1,jobs)==JPH_PhysicsUpdateError_None);
    JPH_Vec3 angular[3],linear[3];
    for (unsigned k=0;k<3;++k) {
        JPH_BodyInterface_GetAngularVelocity(f.bodies,f.ids[k],&angular[k]);
        JPH_BodyInterface_GetLinearVelocity(f.bodies,f.ids[k],&linear[k]);
        CHECK(isfinite(angular[k].z) && isfinite(linear[k].x));
    }
    CHECK(angular[2].z-angular[0].z<-.001f);
    /* A sibling with eccentric pivot and blend receives a real response. */
    CHECK(fabsf(angular[1].z)+fabsf(linear[1].x)+fabsf(linear[1].y)>1.e-7f);
    JPH_Quat after; JPH_BodyInterface_GetRotation(f.bodies,f.ids[2],&after);
    CHECK(fabsf(after.z)<fabsf(rotated.z));
    JPH_DeliriumTree_UnregisterConnector(f.world,joint);
    JPH_DeliriumTree_UnregisterConnector(f.world,sibling);
    JPH_PhysicsSystem_RemoveConstraint(f.world,joint); JPH_Constraint_Destroy(joint);
    JPH_PhysicsSystem_RemoveConstraint(f.world,sibling); JPH_Constraint_Destroy(sibling);
    destroy(&f);
    puts("PASS shared hinge over-limit correction reaches eccentric sibling");
}
/* A complete mixed tree, eccentric ball anchor, and simultaneous limits.
   Reversed registration order must not determine the topology traversal. */
static void shared_ball_and_point(JPH_JobSystem *jobs)
{
    Fixture f=fixture();
    for (unsigned k=0;k<3;++k) f.drives[k].enabled=0;
    f.nodes[1].childAnchor=(JPH_Vec3){.12f,.08f,0};
    f.tree=create(&f); CHECK(f.tree);
    JPH_PhysicsSystem_AddConstraint(f.world,JPH_MuscleTreeConstraint_AsConstraint(f.tree));
    CHECK(JPH_DeliriumTree_EnableWithPushLimits(f.world,f.ids[0],.1f,100.f,100.f,1.f,1.f));
    JPH_HingeConstraintSettings h; JPH_HingeConstraintSettings_Init(&h);
    h.space=JPH_ConstraintSpace_LocalToBodyCOM;
    h.hingeAxis1=h.hingeAxis2=(JPH_Vec3){0,0,1};
    h.normalAxis1=h.normalAxis2=(JPH_Vec3){1,0,0};
    h.limitsMin=-.1f; h.limitsMax=.1f;
    JPH_SwingTwistConstraintSettings s; JPH_SwingTwistConstraintSettings_Init(&s);
    s.space=JPH_ConstraintSpace_LocalToBodyCOM;
    s.position2=(JPH_RVec3){.12f,.08f,0};
    s.normalHalfConeAngle=s.planeHalfConeAngle=.2f;
    s.twistMinAngle=-.2f; s.twistMaxAngle=.2f;
    const JPH_BodyLockInterface *locks=JPH_PhysicsSystem_GetBodyLockInterfaceNoLock(f.world);
    JPH_BodyLockMultiWrite *lock=JPH_BodyLockInterface_LockMultiWrite(locks,f.ids,3);
    JPH_Body *root=JPH_BodyLockMultiWrite_GetBody(lock,0);
    JPH_Constraint *ball=JPH_DeliriumJoint_CreateSwingTwist(&s,root,JPH_BodyLockMultiWrite_GetBody(lock,1));
    JPH_Constraint *hinge=JPH_DeliriumJoint_CreateHinge(&h,root,JPH_BodyLockMultiWrite_GetBody(lock,2));
    JPH_BodyLockMultiWrite_Destroy(lock); CHECK(ball && hinge);
    JPH_PhysicsSystem_AddConstraint(f.world,ball); JPH_PhysicsSystem_AddConstraint(f.world,hinge);
    CHECK(JPH_DeliriumTree_RegisterConnector(f.world,hinge));
    CHECK(JPH_DeliriumTree_RegisterConnector(f.world,ball));
    JPH_Quat rotated={sinf(.3f),0,0,cosf(.3f)};
    JPH_BodyInterface_SetRotation(f.bodies,f.ids[1],&rotated,JPH_Activation_Activate);
    JPH_Quat hingeRotated={0,0,sinf(.25f),cosf(.25f)};
    JPH_BodyInterface_SetRotation(f.bodies,f.ids[2],&hingeRotated,JPH_Activation_Activate);
    JPH_Vec3 impulse={.1f,.2f,0}; JPH_BodyInterface_AddImpulse(f.bodies,f.ids[1],&impulse);
    CHECK(JPH_PhysicsSystem_Update(f.world,.01f,1,jobs)==JPH_PhysicsUpdateError_None);
    JPH_Quat qr,qc;
    JPH_BodyInterface_GetRotation(f.bodies,f.ids[0],&qr);
    JPH_BodyInterface_GetRotation(f.bodies,f.ids[1],&qc);
    /* q_root^-1 * q_child: initial relative X angle was .6 rad. */
    float relativeX=qr.w*qc.x-qr.x*qc.w-qr.y*qc.z+qr.z*qc.y;
    CHECK(fabsf(relativeX)<sinf(.3f));
    for (unsigned step=0;step<60;++step) {
        CHECK(JPH_PhysicsSystem_Update(f.world,.01f,1,jobs)==JPH_PhysicsUpdateError_None);
        JPH_RVec3 pr,pc,ph; JPH_Vec3 vr,vc,wr,wc;
        JPH_BodyInterface_GetCenterOfMassPosition(f.bodies,f.ids[0],&pr);
        JPH_BodyInterface_GetCenterOfMassPosition(f.bodies,f.ids[1],&pc);
        JPH_BodyInterface_GetCenterOfMassPosition(f.bodies,f.ids[2],&ph);
        JPH_BodyInterface_GetRotation(f.bodies,f.ids[1],&qc);
        /* Rotate eccentric COM-local child anchor by its actual quaternion. */
        float ax=.12f,ay=.08f,az=0;
        float tx=-2*qc.z*ay,ty=2*qc.z*ax,tz=2*(qc.x*ay-qc.y*ax);
        float rx=ax+qc.w*tx+qc.y*tz-qc.z*ty;
        float ry=ay+qc.w*ty+qc.z*tx-qc.x*tz;
        float rz=az+qc.w*tz+qc.x*ty-qc.y*tx;
        CHECK(fabs(pc.x+rx-pr.x)+fabs(pc.y+ry-pr.y)+fabs(pc.z+rz-pr.z)<2.e-5);
        CHECK(fabs(ph.x-pr.x)+fabs(ph.y-pr.y)+fabs(ph.z-pr.z)<2.e-5);
        JPH_BodyInterface_GetLinearVelocity(f.bodies,f.ids[0],&vr);
        JPH_BodyInterface_GetLinearVelocity(f.bodies,f.ids[1],&vc);
        JPH_BodyInterface_GetAngularVelocity(f.bodies,f.ids[0],&wr);
        JPH_BodyInterface_GetAngularVelocity(f.bodies,f.ids[1],&wc);
        CHECK(isfinite(wr.x) && isfinite(wc.x));
        CHECK(fabsf(vc.x+wc.y*rz-wc.z*ry-vr.x)
            +fabsf(vc.y+wc.z*rx-wc.x*rz-vr.y)
            +fabsf(vc.z+wc.x*ry-wc.y*rx-vr.z)<2.e-5f);
    }
    JPH_DeliriumTree_UnregisterConnector(f.world,ball); JPH_DeliriumTree_UnregisterConnector(f.world,hinge);
    JPH_PhysicsSystem_RemoveConstraint(f.world,ball); JPH_PhysicsSystem_RemoveConstraint(f.world,hinge);
    JPH_Constraint_Destroy(ball); JPH_Constraint_Destroy(hinge); destroy(&f);
    puts("PASS shared ball limit, eccentric Point positions/velocities and simultaneous hinge limit");
}
/* Application force must enter the coupled tree once, not be erased by
   root-first rejoin or integrated independently before the articulated stage. */
static void shared_external_force(JPH_JobSystem *jobs)
{
    Fixture f=fixture();
    for (unsigned k=0;k<3;++k) f.drives[k].enabled=0;
    f.tree=create(&f); CHECK(f.tree);
    JPH_PhysicsSystem_AddConstraint(f.world,JPH_MuscleTreeConstraint_AsConstraint(f.tree));
    CHECK(JPH_DeliriumTree_EnableWithPushLimits(f.world,f.ids[0],0,100.f,100.f,1.f,1.f));
    JPH_HingeConstraintSettings h; JPH_HingeConstraintSettings_Init(&h);
    h.space=JPH_ConstraintSpace_LocalToBodyCOM;
    h.hingeAxis1=h.hingeAxis2=(JPH_Vec3){0,0,1};
    h.normalAxis1=h.normalAxis2=(JPH_Vec3){1,0,0};
    h.limitsMin=-2; h.limitsMax=2;
    JPH_SwingTwistConstraintSettings s; JPH_SwingTwistConstraintSettings_Init(&s);
    s.space=JPH_ConstraintSpace_LocalToBodyCOM;
    s.normalHalfConeAngle=s.planeHalfConeAngle=2;
    s.twistMinAngle=-2; s.twistMaxAngle=2;
    const JPH_BodyLockInterface *locks=JPH_PhysicsSystem_GetBodyLockInterfaceNoLock(f.world);
    JPH_BodyLockMultiWrite *lock=JPH_BodyLockInterface_LockMultiWrite(locks,f.ids,3);
    JPH_Body *root=JPH_BodyLockMultiWrite_GetBody(lock,0);
    float inverseMass=JPH_MotionProperties_GetInverseMassUnchecked(JPH_Body_GetMotionProperties(root));
    JPH_Constraint *ball=JPH_DeliriumJoint_CreateSwingTwist(&s,root,JPH_BodyLockMultiWrite_GetBody(lock,1));
    JPH_Constraint *hinge=JPH_DeliriumJoint_CreateHinge(&h,root,JPH_BodyLockMultiWrite_GetBody(lock,2));
    JPH_BodyLockMultiWrite_Destroy(lock); CHECK(ball && hinge);
    JPH_PhysicsSystem_AddConstraint(f.world,ball); JPH_PhysicsSystem_AddConstraint(f.world,hinge);
    CHECK(JPH_DeliriumTree_RegisterConnector(f.world,ball));
    CHECK(JPH_DeliriumTree_RegisterConnector(f.world,hinge));
    JPH_Vec3 force={30,0,0}; JPH_BodyInterface_AddForce(f.bodies,f.ids[1],&force);
    CHECK(JPH_PhysicsSystem_Update(f.world,.01f,1,jobs)==JPH_PhysicsUpdateError_None);
    const float expected=force.x*.01f*inverseMass/3;
    for (unsigned step=0;step<2;++step) {
        for (unsigned k=0;k<3;++k) {
            JPH_Vec3 v; JPH_BodyInterface_GetLinearVelocity(f.bodies,f.ids[k],&v);
            CHECK(fabsf(v.x-expected)<1.e-6f);
            CHECK(fabsf(v.y)+fabsf(v.z)<1.e-6f);
        }
        if (!step) CHECK(JPH_PhysicsSystem_Update(f.world,.01f,1,jobs)==JPH_PhysicsUpdateError_None);
    }
    JPH_DeliriumTree_UnregisterConnector(f.world,ball); JPH_DeliriumTree_UnregisterConnector(f.world,hinge);
    JPH_PhysicsSystem_RemoveConstraint(f.world,ball); JPH_PhysicsSystem_RemoveConstraint(f.world,hinge);
    JPH_Constraint_Destroy(ball); JPH_Constraint_Destroy(hinge); destroy(&f);
    puts("PASS shared external force reaches root/sibling once and is not replayed");
}
int main(void)
{
    layout_and_null();
    CHECK(JPH_Init()); JPH_SetAssertFailureHandler(assertion);
    JobSystemThreadPoolConfig config = {JPH_MAX_PHYSICS_JOBS, JPH_MAX_PHYSICS_BARRIERS, 1};
    JPH_JobSystem *jobs = JPH_JobSystemThreadPool_Create(&config); CHECK(jobs);
    invalid_creation(); execution(jobs); delirium_connector(jobs); character_connectors(jobs); shared_hinge_limit(jobs); shared_ball_and_point(jobs); shared_external_force(jobs);
    JPH_JobSystem_Destroy(jobs); JPH_Shutdown();
    printf("PASS %u C ABI checks\n", checks);
    return 0;
}
