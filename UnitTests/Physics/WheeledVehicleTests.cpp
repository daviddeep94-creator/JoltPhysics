// Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
// SPDX-FileCopyrightText: 2022 Jorrit Rouwe
// SPDX-License-Identifier: MIT

#include "UnitTestFramework.h"
#include "PhysicsTestContext.h"
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Vehicle/PhysicalWheel.h>
#include <Jolt/Physics/Vehicle/WheelSuspension.h>
#include <Jolt/Physics/StateRecorderImpl.h>
#include <Jolt/Physics/Collision/Shape/VoxelShape.h>
#include <Jolt/Physics/Collision/Shape/MutableCompoundShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/TireShape.h>
#include "Layers.h"

TEST_SUITE("WheeledVehicleTests")
{
	enum
	{
		FL_WHEEL,
		FR_WHEEL,
		BL_WHEEL,
		BR_WHEEL
	};

	// Simplified vehicle settings
	struct VehicleSettings
	{
		RVec3		mPosition { 0, 2, 0 };
		int mPhysical = -1;
		float mNormalOuterRadiusExtra = 0.0f;
		float mDriveTorque = 1500.0f; // 物理轮轮毂电机：每轮电机扭矩（引擎+变速箱放大后的轮上扭矩量级）
		float mFriction = 1.0f;
		float mFrontLeftBreakImpulse = FLT_MAX;
        bool		mUseCastSphere = true;
		float		mWheelRadius = 0.3f;
		float		mWheelWidth = 0.1f;
		float		mHalfVehicleLength = 2.0f;
		float		mHalfVehicleWidth = 0.9f;
		float		mHalfVehicleHeight = 0.2f;
		float		mWheelOffsetHorizontal = 1.4f;
		float		mWheelOffsetVertical = 0.18f;
		float		mSuspensionMinLength = 0.3f;
		float		mSuspensionMaxLength = 0.5f;
		float		mMaxSteeringAngle = DegreesToRadians(30);
		bool		mFourWheelDrive = false;
		float		mFrontBackLimitedSlipRatio = 1.4f;
		float		mLeftRightLimitedSlipRatio = 1.4f;
		bool		mAntiRollbar = true;
	};

	static void DestroyPhysicalVehicle(PhysicsTestContext &inContext, VehicleConstraint &inVehicle)
	{
		PhysicsSystem *system = inContext.GetSystem();
		system->RemoveStepListener(&inVehicle);
		system->RemoveConstraint(&inVehicle);
		for (Wheel *wheel : inVehicle.GetWheels())
		{
			system->RemoveConstraint(wheel->mPhysical->mSuspension);
			CHECK(wheel->mPhysical->mSuspension == nullptr);
		}
		WheelPW::DestroyBodies(inContext.GetBodyInterface(), inVehicle);
	}

	// Helper function to create a vehicle
	static VehicleConstraint *AddVehicle(PhysicsTestContext &inContext, VehicleSettings &inSettings)
	{
		// Create vehicle body
		RefConst<Shape> car_shape = OffsetCenterOfMassShapeSettings(Vec3(0, -inSettings.mHalfVehicleHeight, 0), new BoxShape(Vec3(inSettings.mHalfVehicleWidth, inSettings.mHalfVehicleHeight, inSettings.mHalfVehicleLength))).Create().Get();
		BodyCreationSettings car_body_settings(car_shape, inSettings.mPosition, Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING);
		car_body_settings.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
		car_body_settings.mMassPropertiesOverride.mMass = 1500.0f;
		Body *car_body = inContext.GetBodyInterface().CreateBody(car_body_settings);
		inContext.GetBodyInterface().AddBody(car_body->GetID(), EActivation::Activate);

		// Create vehicle constraint
		VehicleConstraintSettings vehicle;
		vehicle.mDrawConstraintSize = 0.1f;
		vehicle.mMaxPitchRollAngle = DegreesToRadians(60.0f);

		// Wheels
		WheelSettingsWV *fl = inSettings.mPhysical >= 0? new WheelSettingsPW : new WheelSettingsWV;
		fl->mPosition = Vec3(inSettings.mHalfVehicleWidth, -inSettings.mWheelOffsetVertical, inSettings.mWheelOffsetHorizontal);
		fl->mMaxSteerAngle = inSettings.mMaxSteeringAngle;
		fl->mMaxHandBrakeTorque = 0.0f; // Front wheel doesn't have hand brake

		WheelSettingsWV *fr = inSettings.mPhysical >= 0? new WheelSettingsPW : new WheelSettingsWV;
		fr->mPosition = Vec3(-inSettings.mHalfVehicleWidth, -inSettings.mWheelOffsetVertical, inSettings.mWheelOffsetHorizontal);
		fr->mMaxSteerAngle = inSettings.mMaxSteeringAngle;
		fr->mMaxHandBrakeTorque = 0.0f; // Front wheel doesn't have hand brake

		WheelSettingsWV *bl = inSettings.mPhysical >= 0? new WheelSettingsPW : new WheelSettingsWV;
		bl->mPosition = Vec3(inSettings.mHalfVehicleWidth, -inSettings.mWheelOffsetVertical, -inSettings.mWheelOffsetHorizontal);
		bl->mMaxSteerAngle = 0.0f;

		WheelSettingsWV *br = inSettings.mPhysical >= 0? new WheelSettingsPW : new WheelSettingsWV;
		br->mPosition = Vec3(-inSettings.mHalfVehicleWidth, -inSettings.mWheelOffsetVertical, -inSettings.mWheelOffsetHorizontal);
		br->mMaxSteerAngle = 0.0f;

		vehicle.mWheels.resize(4);
		vehicle.mWheels[FL_WHEEL] = fl;
		vehicle.mWheels[FR_WHEEL] = fr;
		vehicle.mWheels[BL_WHEEL] = bl;
		vehicle.mWheels[BR_WHEEL] = br;

		for (WheelSettings *w : vehicle.mWheels)
		{
			if (inSettings.mPhysical >= 0)
			{
				WheelSettingsPW *pw = static_cast<WheelSettingsPW *>(w);
				pw->mGeometry = uint(inSettings.mPhysical);
				pw->mNormalOuterRadiusExtra = inSettings.mNormalOuterRadiusExtra;
				pw->mDriveTorque = inSettings.mDriveTorque;
				pw->mFriction = inSettings.mFriction;
				if (w == fl)
					pw->mBreakImpulse = inSettings.mFrontLeftBreakImpulse;
			}
            w->mRadius = inSettings.mWheelRadius;
			w->mWidth = inSettings.mWheelWidth;
			w->mSuspensionMinLength = inSettings.mSuspensionMinLength;
			w->mSuspensionMaxLength = inSettings.mSuspensionMaxLength;
		}

		WheeledVehicleControllerSettings *controller = new WheeledVehicleControllerSettings;
		vehicle.mController = controller;

		// Differential
		controller->mDifferentials.resize(inSettings.mFourWheelDrive? 2 : 1);
		controller->mDifferentials[0].mLeftWheel = FL_WHEEL;
		controller->mDifferentials[0].mRightWheel = FR_WHEEL;
		controller->mDifferentials[0].mLimitedSlipRatio = inSettings.mLeftRightLimitedSlipRatio;
		controller->mDifferentialLimitedSlipRatio = inSettings.mFrontBackLimitedSlipRatio;
		if (inSettings.mFourWheelDrive)
		{
			controller->mDifferentials[1].mLeftWheel = BL_WHEEL;
			controller->mDifferentials[1].mRightWheel = BR_WHEEL;
			controller->mDifferentials[1].mLimitedSlipRatio = inSettings.mLeftRightLimitedSlipRatio;

			// Split engine torque
			controller->mDifferentials[0].mEngineTorqueRatio = controller->mDifferentials[1].mEngineTorqueRatio = 0.5f;
		}

		// Anti rollbars
		if (inSettings.mAntiRollbar)
		{
			vehicle.mAntiRollBars.resize(2);
			vehicle.mAntiRollBars[0].mLeftWheel = FL_WHEEL;
			vehicle.mAntiRollBars[0].mRightWheel = FR_WHEEL;
			vehicle.mAntiRollBars[1].mLeftWheel = BL_WHEEL;
			vehicle.mAntiRollBars[1].mRightWheel = BR_WHEEL;
		}

		// Create the constraint
		VehicleConstraint *constraint = new VehicleConstraint(*car_body, vehicle);

		// Create collision tester
		RefConst<VehicleCollisionTester> tester;
		if (inSettings.mPhysical >= 0)
        {
            CHECK(WheelPW::CreateBodies(inContext.GetBodyInterface(), *constraint));
            uint8 shapes[4];
            float inner[4], outer[4];
            for (int i = 0; i < 4; ++i)
            {
                shapes[i] = uint8(inSettings.mPhysical);
                inner[i] = inSettings.mWheelRadius;
                outer[i] = inSettings.mWheelRadius;
            }
            tester = new VehicleCollisionTesterCastPhysicalWheel(Layers::MOVING, 0.1f, shapes, inner, outer, 4);
        }
        else if (inSettings.mUseCastSphere)
			tester = new VehicleCollisionTesterCastSphere(Layers::MOVING, 0.5f * inSettings.mWheelWidth);
		else
			tester = new VehicleCollisionTesterRay(Layers::MOVING);
		constraint->SetVehicleCollisionTester(tester);

		// Only the vehicle receives OnStep. It updates each suspension before the controller.
		if (inSettings.mPhysical >= 0)
		{
			auto *pw_tester = static_cast<const VehicleCollisionTesterCastPhysicalWheel *>(tester.GetPtr());
			for (uint i = 0; i < 4; ++i)
			{
				Wheel *w = constraint->GetWheel(i);
				const auto &ws = static_cast<const WheelSettingsPW &>(*w->GetSettings());
				auto *s = new WheelSuspension(*car_body, *w->mPhysical->mBody, *car_body, *w->mPhysical,
					ws.mPosition, ws.mSuspensionDirection, ws.mSuspensionRestLength, ws.mSuspensionMinLength,
					ws.mSuspensionMaxLength, *pw_tester, i);
				inContext.GetSystem()->AddConstraint(s);
				CHECK(w->mPhysical->mSuspension == s);
			}
		}

		// Add to the world
		inContext.GetSystem()->AddConstraint(constraint);
		inContext.GetSystem()->AddStepListener(constraint);
		return constraint;
	}

	static void CheckOnGround(VehicleConstraint *inConstraint, const VehicleSettings &inSettings, const BodyID &inGroundID)
	{
		// Between min and max suspension length
		RVec3 pos = inConstraint->GetVehicleBody()->GetPosition();
		CHECK(pos.GetY() > inSettings.mSuspensionMinLength + inSettings.mWheelOffsetVertical + inSettings.mHalfVehicleHeight);
		CHECK(pos.GetY() < inSettings.mSuspensionMaxLength + inSettings.mWheelOffsetVertical + inSettings.mHalfVehicleHeight);

		// Wheels touching ground
		for (const Wheel *w : inConstraint->GetWheels())
			CHECK(w->GetContactBodyID() == inGroundID);
	}

	TEST_CASE("PhysicalWheelObstacle")
    {
        for (bool movable : { false, true })
        {
            CAPTURE(movable);
            PhysicsTestContext c;
            c.CreateFloor();
            VehicleSettings settings;
            settings.mPhysical = 0;
            settings.mFourWheelDrive = true;
            Ref<VehicleConstraint> v = AddVehicle(c, settings);
            c.Simulate(2.0f);
            // The obstacles are below the chassis. Only the tire can hit them.
            float wx = movable && v->GetWheel(0)->mPhysical != nullptr ? v->GetWheel(0)->mPhysical->mBody->GetPosition().GetX() : 0.9f;
            Body &box = c.CreateBox(RVec3(wx, 0.19f, 2.6f), Quat::sIdentity(), movable? EMotionType::Dynamic : EMotionType::Static,
                EMotionQuality::Discrete, movable? Layers::MOVING : Layers::NON_MOVING, Vec3(0.12f, 0.19f, 0.10f));
            if (!movable) c.CreateBox(RVec3(-0.9f, 0.19f, 2.6f), Quat::sIdentity(), EMotionType::Static, EMotionQuality::Discrete, Layers::NON_MOVING, Vec3(0.12f, 0.19f, 0.10f));
            auto *controller = static_cast<WheeledVehicleController *>(v->GetController());
            float box_z0 = box.GetPosition().GetZ();
            controller->SetDriverInput(1, 0, 0, 0);
            c.GetBodyInterface().ActivateBody(v->GetVehicleBody()->GetID());
            bool tire_hit = false;
            for (int step = 0; step < 120; ++step)
            {
                c.SimulateSingleStep();
                tire_hit |= c.GetSystem()->WereBodiesInContact(v->GetWheel(0)->mPhysical->mBody->GetID(), box.GetID());
            }
            CHECK(tire_hit);
            if (movable) CHECK(box.GetPosition().GetZ() > box_z0 + 0.5f);
            else
            {
                CHECK(v->GetVehicleBody()->GetPosition().GetZ() > 0.3f);
                // 对称障碍不要求向特定一侧漂移，接触由上方逐步检查。
            }
            DestroyPhysicalVehicle(c, *v);
        }
    }

    TEST_CASE("PhysicalWheelVoxelRoad")
    {
        for (int kind = 0; kind < 2; ++kind)
        {
            CAPTURE(kind);
            Array<uint64> bits;
            bits.resize(16 * 40, ~uint64(0));
            PhysicsTestContext c;
            BodyCreationSettings road(new VoxelShape(64, 4, 160, 0.1f, bits.data()), RVec3(0, -0.2f, 4), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING);
            Body &floor = c.CreateBody(road, EActivation::DontActivate);
            VehicleSettings settings;
            settings.mPhysical = kind;
            settings.mFourWheelDrive = true;
            settings.mWheelWidth = 0.15f;
            Ref<VehicleConstraint> v = AddVehicle(c, settings);
            c.Simulate(2.0f);
            Wheel *w = v->GetWheel(0);
            CHECK(w->GetContactBodyID() == floor.GetID());
            Quat q = w->mPhysical->mBody->GetRotation();
            static_cast<WheeledVehicleController *>(v->GetController())->SetDriverInput(1, 0, 0, 0);
            c.GetBodyInterface().ActivateBody(v->GetVehicleBody()->GetID());
            c.Simulate(1.5f);
            CHECK(v->GetVehicleBody()->GetPosition().GetZ() > 0.3f);
            CHECK(abs(q.Dot(w->mPhysical->mBody->GetRotation())) < 0.9999f);
            CHECK(w->mPhysical->mBody->GetPosition().GetY() > 0.2f);
            DestroyPhysicalVehicle(c, *v);
        }
    }

    TEST_CASE("PhysicalWheelTread")
    {
        for (bool corner : {false, true})
        {
            Array<uint64> bits;
            bits.resize(4 * 4 * 8, 0);
            for (int z = 0; z < 32; ++z)
                for (int y = 0; y < 16; ++y)
                    for (int x = 0; x < 16; ++x)
                        if (y < 4 + (corner ? max(0, 18 - z) / 3 : 0) || (corner && z >= 20))
                            bits[x/4 + 4*(y/4) + 16*(z/4)] |= uint64(1) << ((x&3) + 4*(y&3) + 16*(z&3));
            PhysicsTestContext c;
            BodyCreationSettings road(new VoxelShape(16,16,32,0.1f,bits.data()), RVec3(0,0.4f,0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING);
            Body &floor = c.CreateBody(road, EActivation::DontActivate);
            BodyCreationSettings wheel(new TireShape(new SphereShape(0.3f),0.3f,0.1f), RVec3(0,0.36f,0.04f), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING);
            wheel.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
            wheel.mMassPropertiesOverride.mMass = 20;
            Body &body = c.CreateBody(wheel, EActivation::Activate);
            if (corner) body.SetLinearVelocity(Vec3(0,-1,4));
            c.SimulateSingleStep();
            CHECK(c.GetSystem()->WereBodiesInContact(floor.GetID(), body.GetID()));
			// Outer tread is only a speculative contact for normal load. It must not
			// push the wheel up like a hard shell.
			if (!corner) CHECK(body.GetLinearVelocity().GetY() < 0.1f);
            c.Simulate(1.0f);
            // Outer tread no longer pushes the tire out: the inner shape is the only
            // hard support, so the wheel settles slightly lower than the old shell behavior.
            CHECK(body.GetPosition().GetY() > 0.27f);
            if (corner) CHECK(body.GetPosition().GetZ() < 0.16f);
        }
    }

    TEST_CASE("PhysicalWheelTractionSteer")
    {
        for (float direction : { 1.0f, -1.0f })
        {
            for (bool enabled : { false, true })
            {
                PhysicsTestContext c;
                Array<uint64> bits(32 * 64, ~uint64(0));
                BodyCreationSettings road(new VoxelShape(128, 4, 256, 0.1f, bits.data()), RVec3(0, -0.2f, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING);
                c.CreateBody(road, EActivation::DontActivate);
                VehicleSettings s;
                s.mPhysical = 0;
                s.mWheelRadius = 0.4f;
                s.mWheelWidth = 0.15f;
                s.mNormalOuterRadiusExtra = 0.1f;
                s.mDriveTorque = 2000;
                Ref<VehicleConstraint> v = AddVehicle(c, s);
                c.Simulate(2.0f);
                Body *car = v->GetVehicleBody();
                Vec3 velocity = Vec3::sAxisZ() * (direction * 4.0f);
                c.GetBodyInterface().SetLinearVelocity(car->GetID(), velocity);
                for (Wheel *w : v->GetWheels())
                {
                    c.GetBodyInterface().SetLinearVelocity(w->mPhysical->mBody->GetID(), velocity);
                    w->mPhysical->SetAngularVelocity(direction * 10.0f);
                    if (!enabled)
                    {
                        auto &curve = const_cast<WheelSettingsWV *>(w->mPhysical->GetSettings())->mLateralFriction;
                        curve.Clear();
                        curve.AddPoint(0, 1);
                    }
                }
                auto *controller = static_cast<WheeledVehicleController *>(v->GetController());
                controller->SetDriverInput(direction, 1, 0, 0);
                c.Simulate(1.0f);
                Vec3 forward = car->GetRotation() * Vec3::sAxisZ();
                float yaw = RadiansToDegrees(atan2f(forward.GetX(), forward.GetZ()));
                float surface = v->GetWheel(0)->GetAngularVelocity() * s.mWheelRadius;
                MESSAGE("drive=" << direction << " TCS=" << enabled << " yaw=" << yaw << " surface=" << surface << " speed=" << car->GetLinearVelocity().Dot(forward));
                if (enabled)
                {
                    CHECK(abs(yaw) > 5.0f);
                    CHECK(abs(surface) < 20.0f);
                }
                DestroyPhysicalVehicle(c, *v);
            }
        }
    }

    TEST_CASE("PhysicalWheelSteerStop")
    {
        PhysicsTestContext c;
        c.CreateFloor();
        VehicleSettings s;
        s.mPhysical = 0;
        s.mWheelRadius = 0.5f;
        s.mWheelWidth = 0.15f;
        s.mWheelOffsetHorizontal = 1.3f;
        s.mWheelOffsetVertical = -0.5f;
        s.mSuspensionMinLength = 0.35f;
        s.mSuspensionMaxLength = 0.65f;
        s.mDriveTorque = 500;
        Ref<VehicleConstraint> v = AddVehicle(c, s);
        for (Wheel *w : v->GetWheels()) w->mPhysical->mBody->SetFriction(10);
        Body *car = v->GetVehicleBody();
        auto *ctrl = static_cast<WheeledVehicleController *>(v->GetController());
        c.Simulate(3.0f);
        c.GetBodyInterface().ActivateBody(car->GetID());
        for (int i = 0; i < 420; ++i)
        {
            ctrl->SetDriverInput(i < 150 ? 1.f : 0.f, i >= 120 && i < 150 ? 1.f : 0.f, i >= 150 && i < 270 ? 1.f : 0.f, 0);
            c.SimulateSingleStep();
            float off = 0, err = 0;
            for (Wheel *w : v->GetWheels())
            {
                Body *b = w->mPhysical->mBody;
                Vec3 axis = b->GetRotation() * Vec3::sAxisY();
                off = max(off, axis.Cross(b->GetAngularVelocity() - car->GetAngularVelocity()).Length());
                Vec3 rel = Vec3(car->GetWorldTransform().InversedRotationTranslation() * b->GetCenterOfMassPosition()) - w->GetSettings()->mPosition;
                err = max(err, rel.Cross(w->GetSettings()->mSuspensionDirection).Length());
            }
            Vec3 vel = car->GetRotation().Conjugated() * car->GetLinearVelocity();
            if (i == 119) CHECK(vel.GetZ() > 3.0f);
            if (i == 149) CHECK(abs(car->GetAngularVelocity().GetY()) > 0.3f);
            if (i >= 269)
            {
                CHECK(off < 0.02f);
                CHECK(err < 0.002f);
                CHECK(vel.Length() < 0.02f);
                CHECK(car->GetAngularVelocity().Length() < 0.02f);
            }
        }
        DestroyPhysicalVehicle(c, *v);
    }

    TEST_CASE("PhysicalWheelVoxelRest")
    {
        for (int kind = 0; kind < 2; ++kind)
        {
            CAPTURE(kind);
            Array<uint64> bits;
            bits.resize(16 * 40, ~uint64(0));
            PhysicsTestContext c;
            BodyCreationSettings road(new VoxelShape(64, 4, 160, 0.1f, bits.data()), RVec3(0, -0.2f, 4), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING);
            c.CreateBody(road, EActivation::DontActivate);
            VehicleSettings settings;
            settings.mPhysical = kind;
            settings.mFourWheelDrive = true;
            // 故意不落在体素格中心：检查平地静止不产生横向漂移
            settings.mPosition = RVec3(0.037f, 2.0f, 4.061f);
            settings.mWheelWidth = 0.15f;
            settings.mNormalOuterRadiusExtra = 0.1f;
            Ref<VehicleConstraint> v = AddVehicle(c, settings);
            Body *car = v->GetVehicleBody();
            c.Simulate(3.0f);
            RVec3 p0 = car->GetPosition();
            c.Simulate(2.0f);
            RVec3 p1 = car->GetPosition();
            CHECK(abs(p1.GetX() - p0.GetX()) < 0.005_r);
            CHECK(abs(p1.GetZ() - p0.GetZ()) < 0.005_r);
            for (Wheel *w : v->GetWheels())
            {
                Body *wb = w->mPhysical->mBody;
                CHECK(wb->GetLinearVelocity().Length() < 0.01f);
                CHECK(wb->GetAngularVelocity().Length() < 0.01f);
            }
            DestroyPhysicalVehicle(c, *v);
        }
    }

    TEST_CASE("PhysicalWheelDrive")
    {
        for (int kind = 0; kind < 2; ++kind)
        {
            CAPTURE(kind);
            PhysicsTestContext c;
            BodyID floor = c.CreateFloor().GetID();
            VehicleSettings settings;
            settings.mPhysical = kind;
            Ref<VehicleConstraint> v = AddVehicle(c, settings);
            Body *car = v->GetVehicleBody();
            c.Simulate(5.0f);
            CHECK_FALSE(car->IsActive());
            float load = 0;
            for (Wheel *wheel : v->GetWheels())
            {
                Body *body = wheel->mPhysical->mBody;
                CHECK_FALSE(body->IsActive());
                CHECK(body->GetFriction() == settings.mFriction); // Compliance never changes the material coefficient.
                CHECK(wheel->GetContactBodyID() == floor);
                CHECK(wheel->GetSuspensionLength() >= settings.mSuspensionMinLength - 0.01f);
                CHECK(wheel->GetSuspensionLength() < settings.mSuspensionMaxLength);
                load += wheel->GetSuspensionLambda();
            }
            CHECK(abs(load * 60 / (1580 * 9.81f) - 1) < 0.05f);
            auto *controller = static_cast<WheeledVehicleController *>(v->GetController());
            controller->SetDriverInput(1, 0, 0, 0);
            c.GetBodyInterface().ActivateBody(car->GetID());
            c.Simulate(2.0f);
            CHECK(car->GetPosition().GetZ() > 1);
            StateRecorderImpl saved;
            c.GetSystem()->SaveState(saved);
            StateRecorderImpl frames[12];
            for (auto &frame : frames)
            {
                c.SimulateSingleStep();
                c.GetSystem()->SaveState(frame);
            }
            saved.Rewind();
            CHECK(c.GetSystem()->RestoreState(saved));
            for (auto &frame : frames)
            {
                c.SimulateSingleStep();
                StateRecorderImpl replay;
                c.GetSystem()->SaveState(replay);
                CHECK(replay.GetData() == frame.GetData());
            }
            float speed = car->GetLinearVelocity().GetZ();
            controller->SetDriverInput(0, 0, 0, 0);
            c.Simulate(0.5f);
            CHECK(car->GetLinearVelocity().GetZ() > 0.90f * speed);
            for (Wheel *wheel : v->GetWheels()) CHECK_FALSE(wheel->mPhysical->mMotor.IsActive());
            speed = car->GetLinearVelocity().GetZ();
            controller->SetDriverInput(0, 0, 1, 0);
            c.Simulate(2.0f);
            CHECK(abs(car->GetLinearVelocity().GetZ()) < speed);
            DestroyPhysicalVehicle(c, *v);
        }
    }

	TEST_CASE("PhysicalWheelSuspensionSplit")
	{
		PhysicsTestContext c;
		c.ZeroGravity();
		VehicleSettings settings;
		settings.mPhysical = 0;
		Ref<VehicleConstraint> v = AddVehicle(c, settings);
		Body *car = v->GetVehicleBody();
		auto *controller = static_cast<WheeledVehicleController *>(v->GetController());
		controller->SetDriverInput(1, 0, 0, 0);
		c.SimulateSingleStep();

		// Keep the new island clear of the chassis, preserving both world anchors.
		Body &rear = c.CreateBox(RVec3(0, 1.32f, -1.4f), Quat::sIdentity(), EMotionType::Dynamic,
			EMotionQuality::Discrete, Layers::MOVING, Vec3(0.7f, 0.1f, 0.2f));
		Vec3 local[2];
		for (uint i : { BL_WHEEL, BR_WHEEL })
		{
			WheelPW &w = *v->GetWheel(i)->mPhysical;
			CHECK(w.mMotor.IsActive());
			RVec3 anchor = car->GetWorldTransform() * w.GetSettings()->mPosition;
			local[i - BL_WHEEL] = Vec3(rear.GetWorldTransform().InversedRotationTranslation() * anchor);
			w.mSuspension->Rebind(rear, local[i - BL_WHEEL]);
			CHECK(w.mSuspension->GetBody1() == &rear);
			CHECK_FALSE(w.mMotor.IsActive());
			CHECK_FALSE(w.mBody->GetCollisionGroup().CanCollide(rear.GetCollisionGroup()));
			CHECK(w.mBody->GetCollisionGroup().CanCollide(car->GetCollisionGroup()));
			w.mBody->SetAngularVelocity(w.mWorldRight * 5.0f);
		}

		// Move just the island. Its wheels must follow through the guide constraints.
		rear.SetLinearVelocity(Vec3(0, 0, -2));
		c.SimulateSingleStep();
		for (uint i : { BL_WHEEL, BR_WHEEL })
			CHECK_FALSE(v->GetWheel(i)->mPhysical->mMotor.IsActive());
		controller->SetDriverInput(0, 0, 1, 1);
		c.Simulate(0.25f);
		CHECK(rear.GetPosition().GetZ() < -1.6f);
		for (uint i : { BL_WHEEL, BR_WHEEL })
		{
			WheelPW &w = *v->GetWheel(i)->mPhysical;
			CHECK_FALSE(w.mDetached);
			CHECK(w.mBrakeImpulse == 0.0f);
			CHECK(w.mBody->GetAngularVelocity().Length() > 4.0f);
			Vec3 delta = Vec3(rear.GetWorldTransform().InversedRotationTranslation() * w.mBody->GetCenterOfMassPosition()) - local[i - BL_WHEEL];
			CHECK(delta.Cross(w.GetSettings()->mSuspensionDirection).Length() < 0.01f);
			CHECK(w.GetSuspensionLength() >= settings.mSuspensionMinLength - 0.01f);
			CHECK(w.GetSuspensionLength() <= settings.mSuspensionMaxLength + 0.01f);
		}

		// Destroying one mount must not prevent the other front wheel from driving.
		WheelPW &front = *v->GetWheel(FL_WHEEL)->mPhysical;
		front.mSuspension->Detach();
		front.mSuspension->Rebind(rear, Vec3::sZero());
		controller->SetDriverInput(1, 0, 0, 0);
		c.SimulateSingleStep();
		CHECK(front.mSuspension->IsDetached());
		CHECK(front.mDetached);
		CHECK_FALSE(front.mMotor.IsActive());
		CHECK(v->GetWheel(FR_WHEEL)->mPhysical->mMotor.IsActive());
		DestroyPhysicalVehicle(c, *v);
	}

	TEST_CASE("PhysicalWheelGuideBreakImpulse")
	{
		for (Vec3 axis : { Vec3::sAxisX(), Vec3::sAxisZ(), Vec3(1, 0, 1).Normalized() })
		{
			PhysicsTestContext c;
			c.ZeroGravity();
			VehicleSettings settings;
			settings.mPhysical = 0;
			settings.mFrontLeftBreakImpulse = 2500.0f;
			Ref<VehicleConstraint> v = AddVehicle(c, settings);
			WheelPW &w = *v->GetWheel(FL_WHEEL)->mPhysical;
			// A free-air impulse loads only the guide rows, not the road probe.
			w.mBody->AddImpulse(axis * 3000.0f);
			c.SimulateSingleStep();
			CHECK_FALSE(w.HasContact());
			CHECK(w.mSuspension->GetStructuralImpulse() > 2500.0f);
			c.SimulateSingleStep();
			CHECK(w.mDetached);
			CHECK_FALSE(v->GetWheel(FR_WHEEL)->mPhysical->mDetached);
			DestroyPhysicalVehicle(c, *v);
		}
	}

	TEST_CASE("PhysicalWheelSpringTravelDoesNotBreak")
	{
		PhysicsTestContext c;
		c.ZeroGravity();
		VehicleSettings settings;
		settings.mPhysical = 0;
		settings.mSuspensionMaxLength = 0.8f;
		settings.mFrontLeftBreakImpulse = 500.0f;
		Ref<VehicleConstraint> v = AddVehicle(c, settings);
		WheelPW &w = *v->GetWheel(FL_WHEEL)->mPhysical;
		// Symmetric compression avoids introducing pitch/roll and guide forces.
		for (Wheel *wheel : v->GetWheels())
			wheel->mPhysical->mBody->SetLinearVelocity(Vec3(0, 5, 0));
		c.SimulateSingleStep();
		CHECK(w.GetSuspensionLength() > settings.mSuspensionMinLength);
		CHECK(w.GetSuspensionLength() < settings.mSuspensionMaxLength);
		CHECK(abs(w.Wheel::GetSuspensionLambda()) > 1.0f);
		CHECK(w.mSuspension->GetStructuralImpulse() < 1.0f);
		w.mSuspension->SetBreakImpulse(1.0f);
		c.SimulateSingleStep();
		CHECK_FALSE(w.mDetached);
		w.mSuspension->SetBreakImpulse(0.0f);
		w.mBody->AddImpulse(Vec3(1000, 0, 0));
		c.SimulateSingleStep();
		CHECK(w.mSuspension->GetStructuralImpulse() > 500.0f);
		c.SimulateSingleStep();
		CHECK_FALSE(w.mDetached);
		DestroyPhysicalVehicle(c, *v);
	}

	TEST_CASE("PhysicalWheelTravelStopsBreak")
	{
		for (float direction : { -1.0f, 1.0f })
		{
			PhysicsTestContext c;
			c.ZeroGravity();
			VehicleSettings settings;
			settings.mPhysical = 0;
			Ref<VehicleConstraint> v = AddVehicle(c, settings);
			WheelPW &w = *v->GetWheel(FL_WHEEL)->mPhysical;
			w.mSuspension->SetBreakImpulse(500.0f);
			// Place the wheel just beyond the selected stop and load it outwards.
			float length = direction > 0? settings.mSuspensionMinLength - 0.001f : settings.mSuspensionMaxLength + 0.001f;
			RVec3 origin = v->GetVehicleBody()->GetWorldTransform() * w.GetSettings()->mPosition;
			c.GetBodyInterface().SetPosition(w.mBody->GetID(), origin - length * Vec3::sAxisY(), EActivation::Activate);
			w.mBody->AddImpulse(Vec3(0, direction * 1000, 0));
			c.SimulateSingleStep();
			CHECK(w.mSuspension->GetStructuralImpulse() > 500.0f);
			c.SimulateSingleStep();
			CHECK(w.mDetached);
			DestroyPhysicalVehicle(c, *v);
		}
	}

	TEST_CASE("PhysicalWheelBreakImpulse")
	{
		PhysicsTestContext c;
		c.CreateFloor();
		VehicleSettings settings;
		settings.mPhysical = 0;
		settings.mFrontLeftBreakImpulse = 1.0f;
		Ref<VehicleConstraint> v = AddVehicle(c, settings);
		WheelPW &w = *v->GetWheel(FL_WHEEL)->mPhysical;
		c.SimulateSingleStep();
		CHECK_FALSE(w.mDetached);
		CHECK(w.mBody->GetMotionProperties()->GetInverseInertiaDiagonal().GetX() == 0.0f);
		for (int i = 0; i < 120 && !w.mDetached; ++i)
			c.SimulateSingleStep();
		CHECK(w.mDetached);
		CHECK(w.mSuspension->IsDetached());
		CHECK_FALSE(w.mSuspension->IsActive());
		CHECK_FALSE(w.HasContact());
		CHECK(w.mBody->GetMotionProperties()->GetInverseInertiaDiagonal().GetX() > 0.0f);
		CHECK_FALSE(v->GetWheel(FR_WHEEL)->mPhysical->mDetached);
		DestroyPhysicalVehicle(c, *v);
	}

	TEST_CASE("PhysicalWheelBrakeImpulse")
	{
		// Without ground friction, a full brake should stop spin in one step without reversing it.
		for (float spin : { -5.0f, 5.0f })
		{
			CAPTURE(spin);
			PhysicsTestContext c;
			c.ZeroGravity();
			VehicleSettings settings;
			settings.mPhysical = 0;
			Ref<VehicleConstraint> v = AddVehicle(c, settings);
			for (Wheel *wheel : v->GetWheels())
				wheel->mPhysical->SetAngularVelocity(spin);
			auto *controller = static_cast<WheeledVehicleController *>(v->GetController());
			controller->SetDriverInput(0, 0, 0, 1);
			c.SimulateSingleStep();
			for (uint i : { FL_WHEEL, FR_WHEEL })
				CHECK(v->GetWheel(i)->mPhysical->mBody->GetAngularVelocity().Length() > 4.9f);
			for (uint i : { BL_WHEEL, BR_WHEEL })
				CHECK(v->GetWheel(i)->mPhysical->mBody->GetAngularVelocity().Length() < 0.05f);
			controller->SetDriverInput(0, 0, 1, 0);
			c.SimulateSingleStep();
			for (Wheel *wheel : v->GetWheels())
				CHECK(wheel->mPhysical->mBody->GetAngularVelocity().Length() < 0.05f);
			DestroyPhysicalVehicle(c, *v);
		}
	}

    TEST_CASE("TestBasicWheeledVehicle")
	{
		PhysicsTestContext c;
		BodyID floor_id = c.CreateFloor().GetID();

		VehicleSettings settings;
		VehicleConstraint *constraint = AddVehicle(c, settings);
		Body *body = constraint->GetVehicleBody();
		WheeledVehicleController *controller = static_cast<WheeledVehicleController *>(constraint->GetController());

		// Should start at specified position
		CHECK_APPROX_EQUAL(body->GetPosition(), settings.mPosition);

		// After 1 step we should not be at ground yet
		c.SimulateSingleStep();
		for (const Wheel *w : constraint->GetWheels())
			CHECK(w->GetContactBodyID().IsInvalid());
		CHECK(controller->GetTransmission().GetCurrentGear() == 0);

		// After 1 second we should be on ground but not moving horizontally
		c.Simulate(1.0f);
		CheckOnGround(constraint, settings, floor_id);
		RVec3 pos1 = body->GetPosition();
		CHECK_APPROX_EQUAL(pos1.GetX(), 0); // Not moving horizontally
		CHECK_APPROX_EQUAL(pos1.GetZ(), 0);
		CHECK(controller->GetTransmission().GetCurrentGear() == 0);

		// Start driving forward
		controller->SetDriverInput(1.0f, 0.0f, 0.0f, 0.0f);
		c.GetBodyInterface().ActivateBody(body->GetID());
		c.Simulate(2.0f);
		CheckOnGround(constraint, settings, floor_id);
		RVec3 pos2 = body->GetPosition();
		CHECK_APPROX_EQUAL(pos2.GetX(), 0, 1.0e-2_r); // Not moving left/right
		CHECK(pos2.GetZ() > pos1.GetZ() + 1.0f); // Moving in Z direction
		Vec3 vel = body->GetLinearVelocity();
		CHECK_APPROX_EQUAL(vel.GetX(), 0, 2.0e-2f); // Not moving left/right
		CHECK(vel.GetZ() > 1.0f); // Moving in Z direction
		CHECK(controller->GetTransmission().GetCurrentGear() > 0);

		// Brake
		controller->SetDriverInput(0.0f, 0.0f, 1.0f, 0.0f);
		c.GetBodyInterface().ActivateBody(body->GetID());
		c.Simulate(5.0f);
		CheckOnGround(constraint, settings, floor_id);
		CHECK(!body->IsActive()); // Car should have gone to sleep
		RVec3 pos3 = body->GetPosition();
		CHECK_APPROX_EQUAL(pos3.GetX(), 0, 2.0e-2_r); // Not moving left/right
		CHECK(pos3.GetZ() > pos2.GetZ() + 1.0f); // Moving in Z direction while braking
		vel = body->GetLinearVelocity();
		CHECK_APPROX_EQUAL(vel, Vec3::sZero(), 1.0e-3f); // Not moving

		// Start driving backwards
		controller->SetDriverInput(-1.0f, 0.0f, 0.0f, 0.0f);
		c.GetBodyInterface().ActivateBody(body->GetID());
		c.Simulate(2.0f);
		CheckOnGround(constraint, settings, floor_id);
		RVec3 pos4 = body->GetPosition();
		CHECK_APPROX_EQUAL(pos4.GetX(), 0, 3.0e-2_r); // Not moving left/right
		CHECK(pos4.GetZ() < pos3.GetZ() - 1.0f); // Moving in -Z direction
		vel = body->GetLinearVelocity();
		CHECK_APPROX_EQUAL(vel.GetX(), 0, 5.0e-2f); // Not moving left/right
		CHECK(vel.GetZ() < -1.0f); // Moving in -Z direction
		CHECK(controller->GetTransmission().GetCurrentGear() < 0);

		// Brake
		controller->SetDriverInput(0.0f, 0.0f, 1.0f, 0.0f);
		c.GetBodyInterface().ActivateBody(body->GetID());
		c.Simulate(5.0f);
		CheckOnGround(constraint, settings, floor_id);
		CHECK(!body->IsActive()); // Car should have gone to sleep
		RVec3 pos5 = body->GetPosition();
		CHECK_APPROX_EQUAL(pos5.GetX(), 0, 7.0e-2_r); // Not moving left/right
		CHECK(pos5.GetZ() < pos4.GetZ() - 1.0f); // Moving in -Z direction while braking
		vel = body->GetLinearVelocity();
		CHECK_APPROX_EQUAL(vel, Vec3::sZero(), 1.0e-3f); // Not moving

		// Turn right
		controller->SetDriverInput(1.0f, 1.0f, 0.0f, 0.0f);
		c.GetBodyInterface().ActivateBody(body->GetID());
		c.Simulate(2.0f);
		CheckOnGround(constraint, settings, floor_id);
		Vec3 omega = body->GetAngularVelocity();
		CHECK(omega.GetY() < -0.4f); // Rotating right
		CHECK(controller->GetTransmission().GetCurrentGear() > 0);

		// Hand brake
		controller->SetDriverInput(0.0f, 0.0f, 0.0f, 1.0f);
		c.GetBodyInterface().ActivateBody(body->GetID());
		c.Simulate(7.0f);
		CheckOnGround(constraint, settings, floor_id);
		CHECK(!body->IsActive()); // Car should have gone to sleep
		vel = body->GetLinearVelocity();
		CHECK_APPROX_EQUAL(vel, Vec3::sZero(), 1.0e-3f); // Not moving

		// Turn left
		controller->SetDriverInput(1.0f, -1.0f, 0.0f, 0.0f);
		c.GetBodyInterface().ActivateBody(body->GetID());
		c.Simulate(2.0f);
		CheckOnGround(constraint, settings, floor_id);
		omega = body->GetAngularVelocity();
		CHECK(omega.GetY() > 0.4f); // Rotating left
		CHECK(controller->GetTransmission().GetCurrentGear() > 0);
	}

	TEST_CASE("TestLSDifferential")
	{
		struct Test
		{
			RVec3	mBlockPosition;		// Location of the box under the vehicle
			bool	mFourWheelDrive;	// 4WD or not
			float	mFBLSRatio;			// Limited slip ratio front-back
			float	mLRLSRatio;			// Limited slip ratio left-right
			bool	mFLHasContactPre;	// Which wheels should be in contact with the ground prior to the test
			bool	mFRHasContactPre;
			bool	mBLHasContactPre;
			bool	mBRHasContactPre;
			bool	mShouldMove;		// If the vehicle should be able to drive off the block
		};

		Test tests[] = {
			// Block Position,			4WD,	FBSlip,		LRSlip		FLPre,	FRPre,	BLPre,	BRPre,	ShouldMove
			{ RVec3(1, 0.5f, 0),		true,	FLT_MAX,	FLT_MAX,	false,	true,	false,	true,	false	},		// Block left, no limited slip -> vehicle can't move
			{ RVec3(1, 0.5f, 0),		true,	1.4f,		FLT_MAX,	false,	true,	false,	true,	false	},		// Block left, only FB limited slip -> vehicle can't move
			{ RVec3(1, 0.5f, 0),		true,	1.4f,		1.4f,		false,	true,	false,	true,	true	},		// Block left, limited slip -> vehicle drives off
			{ RVec3(-1, 0.5f, 0),		true,	FLT_MAX,	FLT_MAX,	true,	false,	true,	false,	false	},		// Block right, no limited slip -> vehicle can't move
			{ RVec3(-1, 0.5f, 0),		true,	1.4f,		FLT_MAX,	true,	false,	true,	false,	false	},		// Block right, only FB limited slip -> vehicle can't move
			{ RVec3(-1, 0.5f, 0),		true,	1.4f,		1.4f,		true,	false,	true,	false,	true	},		// Block right, limited slip -> vehicle drives off
			{ RVec3(0, 0.5f, 1.5f),		true,	FLT_MAX,	FLT_MAX,	false,	false,	true,	true,	false	},		// Block front, no limited slip -> vehicle can't move
			{ RVec3(0, 0.5f, 1.5f),		true,	1.4f,		FLT_MAX,	false,	false,	true,	true,	true	},		// Block front, only FB limited slip -> vehicle drives off
			{ RVec3(0, 0.5f, 1.5f),		true,	1.4f,		1.4f,		false,	false,	true,	true,	true	},		// Block front, limited slip -> vehicle drives off
			{ RVec3(0, 0.5f, 1.5f),		false,	1.4f,		1.4f,		false,	false,	true,	true,	false	},		// Block front, limited slip, 2WD -> vehicle can't move
			{ RVec3(0, 0.5f, -1.5f),	true,	FLT_MAX,	FLT_MAX,	true,	true,	false,	false,	false	},		// Block back, no limited slip -> vehicle can't move
			{ RVec3(0, 0.5f, -1.5f),	true,	1.4f,		FLT_MAX,	true,	true,	false,	false,	true	},		// Block back, only FB limited slip -> vehicle drives off
			{ RVec3(0, 0.5f, -1.5f),	true,	1.4f,		1.4f,		true,	true,	false,	false,	true	},		// Block back, limited slip -> vehicle drives off
			{ RVec3(0, 0.5f, -1.5f),	false,	1.4f,		1.4f,		true,	true,	false,	false,	true	},		// Block back, limited slip, 2WD -> vehicle drives off
		};

		for (Test &t : tests)
		{
			PhysicsTestContext c;
			BodyID floor_id = c.CreateFloor().GetID();

			// Box under left side of the vehicle, left wheels won't be touching the ground
			Body &box = c.CreateBox(t.mBlockPosition, Quat::sIdentity(), EMotionType::Static, EMotionQuality::Discrete, Layers::NON_MOVING, Vec3::sReplicate(0.5f));
			box.SetFriction(1.0f);

			// Create vehicle
			VehicleSettings settings;
			settings.mFourWheelDrive = t.mFourWheelDrive;
			settings.mFrontBackLimitedSlipRatio = t.mFBLSRatio;
			settings.mLeftRightLimitedSlipRatio = t.mLRLSRatio;

			VehicleConstraint *constraint = AddVehicle(c, settings);
			Body *body = constraint->GetVehicleBody();
			WheeledVehicleController *controller = static_cast<WheeledVehicleController *>(constraint->GetController());

			// Give the wheels extra grip
			controller->SetTireMaxImpulseCallback(
				[](uint, float &outLongitudinalImpulse, float &outLateralImpulse, float inSuspensionImpulse, float inLongitudinalFriction, float inLateralFriction, float, float, float)
				{
					outLongitudinalImpulse = 10.0f * inLongitudinalFriction * inSuspensionImpulse;
					outLateralImpulse = inLateralFriction * inSuspensionImpulse;
				});

			// Simulate till vehicle rests on block
			bool vehicle_on_floor = false;
			for (float time = 0; time < 2.0f; time += c.GetDeltaTime())
			{
				c.SimulateSingleStep();

				// Check pre condition
				if ((constraint->GetWheel(FL_WHEEL)->GetContactBodyID() == (t.mFLHasContactPre? floor_id : BodyID()))
					&& (constraint->GetWheel(FR_WHEEL)->GetContactBodyID() == (t.mFRHasContactPre? floor_id : BodyID()))
					&& (constraint->GetWheel(BL_WHEEL)->GetContactBodyID() == (t.mBLHasContactPre? floor_id : BodyID()))
					&& (constraint->GetWheel(BR_WHEEL)->GetContactBodyID() == (t.mBRHasContactPre? floor_id : BodyID())))
				{
					vehicle_on_floor = true;
					break;
				}
			}
			CHECK(vehicle_on_floor);
			CHECK_APPROX_EQUAL(body->GetPosition().GetZ(), 0, 0.03_r);

			// Start driving
			controller->SetDriverInput(1.0f, 0, 0, 0);
			c.GetBodyInterface().ActivateBody(body->GetID());
			c.Simulate(2.0f);

			// Check if vehicle had traction
			if (t.mShouldMove)
				CHECK(body->GetPosition().GetZ() > 0.5f);
			else
				CHECK_APPROX_EQUAL(body->GetPosition().GetZ(), 0, 0.06_r);
		}
	}

	TEST_CASE("PhysicalWheelFlippedCeiling")
	{
		for (int kind = 0; kind < 2; ++kind)
		{
			CAPTURE(kind);
			PhysicsTestContext c;
			c.CreateFloor();
			// 天花板 = 翻转后的“地面”：倒置车轮在其上方接触
			Body &ceil_body = c.CreateBox(RVec3(0, 3.2f, 0), Quat::sIdentity(), EMotionType::Static, EMotionQuality::Discrete, Layers::NON_MOVING, Vec3(50, 0.5f, 50));
			VehicleSettings settings;
			settings.mPhysical = kind;
			settings.mFourWheelDrive = true;
			Ref<VehicleConstraint> v = AddVehicle(c, settings);
			v->SetMaxPitchRollAngle(JPH_PI); // 翻车测试：不限制俯仰/横滚
			Body *car = v->GetVehicleBody();
			RVec3 center = car->GetCenterOfMassPosition();
			Quat flip = Quat::sRotation(Vec3::sAxisX(), JPH_PI);
			RVec3 lift(0, 1.5f, 0);
			BodyInterface &bi = c.GetBodyInterface();
			bi.SetPositionAndRotation(car->GetID(), center + lift, flip, EActivation::Activate);
			for (Wheel *w : v->GetWheels())
			{
				Body *wb = w->mPhysical->mBody;
				RVec3 p = center + lift + flip * (wb->GetCenterOfMassPosition() - center);
				bi.SetPositionAndRotation(wb->GetID(), p, flip * wb->GetRotation(), EActivation::Activate);
			}
			// 调整高度：轮顶略压天花板下表面 (3.2-0.5=2.7)
			float max_top = -FLT_MAX;
			for (Wheel *w : v->GetWheels())
				max_top = max(max_top, w->mPhysical->mBody->GetPosition().GetY() + settings.mWheelRadius);
			RVec3 delta(0, 2.71f - max_top, 0);
			bi.SetPosition(car->GetID(), car->GetCenterOfMassPosition() + delta, EActivation::Activate);
			for (Wheel *w : v->GetWheels())
				bi.SetPosition(w->mPhysical->mBody->GetID(), w->mPhysical->mBody->GetPosition() + delta, EActivation::Activate);
			// 反向重力：把翻转后的车压在天花板上（等同于在顶面行驶）
			c.GetSystem()->SetGravity(Vec3(0, 9.81f, 0));
			c.Simulate(3.0f);
			int contact = 0;
			for (Wheel *w : v->GetWheels())
				contact += w->GetContactBodyID() == ceil_body.GetID() ? 1 : 0;
			CHECK(contact == 4);
			float z0 = car->GetPosition().GetZ();
			auto *controller = static_cast<WheeledVehicleController *>(v->GetController());
			controller->SetDriverInput(1, 0, 0, 0);
			c.GetBodyInterface().ActivateBody(car->GetID());
			c.Simulate(2.0f);
			// 翻转 180° 后车头朝 -Z；驱动应沿车头方向（-Z）前进
			CHECK(z0 - car->GetPosition().GetZ() > 1.0f);
			DestroyPhysicalVehicle(c, *v);
		}
	}

	TEST_CASE("TreadDriveProbe")
	{
		struct Combo { float mFriction; float mExtra; };
		for (Combo combo : { Combo { 1.0f, 0.1f }, Combo { 0.1f, 0.1f }, Combo { 0.1f, 0.0f }, Combo { 1.0f, 0.0f }, Combo { 0.3f, 0.1f } })
		{
			float fr = combo.mFriction, extra = combo.mExtra;
			Array<uint64> bits;
			bits.resize(16 * 40, ~uint64(0));
			PhysicsTestContext c;
			BodyCreationSettings road(new VoxelShape(64, 4, 160, 0.1f, bits.data()), RVec3(0, -0.2f, 4), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING);
			c.CreateBody(road, EActivation::DontActivate);
			VehicleSettings settings;
			settings.mPhysical = 0;
			settings.mFourWheelDrive = true;
			settings.mWheelWidth = 0.15f;
			settings.mNormalOuterRadiusExtra = extra;
			settings.mFriction = fr;
			settings.mDriveTorque = 500.0f;
			Ref<VehicleConstraint> v = AddVehicle(c, settings);
			c.Simulate(2.0f);
			auto *controller = static_cast<WheeledVehicleController *>(v->GetController());
			controller->SetDriverInput(1, 0, 0, 0);
			c.GetBodyInterface().ActivateBody(v->GetVehicleBody()->GetID());
			printf("PROBE friction=%.2f extra=%.2f\n", fr, extra);
			for (int s = 0; s < 150; ++s)
			{
				c.SimulateSingleStep();
				const Body *car = v->GetVehicleBody();
				const Wheel *w = v->GetWheel(0);
				const Body *wb = w->mPhysical->mBody;
				Quat q = car->GetRotation();
				Vec3 fwd = q * Vec3::sAxisZ();
				float pitch = atan2f(fwd.GetY(), fwd.GetZ()) * 180.0f / JPH_PI;
				printf("PROBE %d carz=%.4f cary=%.4f carvy=%.4f pitch=%.3f cavx=%.3f wy=%.4f wvy=%.4f omega=%.3f susp=%.4f contact=%d fric=%.3f slam=%.3f\n",
					s, car->GetPosition().GetZ(), car->GetPosition().GetY(), car->GetLinearVelocity().GetY(),
					pitch, car->GetAngularVelocity().GetX(),
					wb->GetPosition().GetY(), wb->GetLinearVelocity().GetY(), w->GetAngularVelocity(),
					w->GetSuspensionLength(), w->GetContactBodyID().IsInvalid() ? 0 : 1, wb->GetFriction(), w->GetSuspensionLambda());
			}
			DestroyPhysicalVehicle(c, *v);
		}
	}

}
