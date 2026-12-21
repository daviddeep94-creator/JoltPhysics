// Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
// SPDX-FileCopyrightText: 2026 Jorrit Rouwe
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Physics/Collision/Shape/Shape.h>
#include <Jolt/Physics/Collision/Shape/SubShapeID.h>
#include <Jolt/Physics/Collision/PhysicsMaterial.h>
#include <Jolt/Core/Array.h>
#include <Jolt/Core/Atomics.h>
#include <mutex>
#include <string.h>

#ifdef JPH_DEBUG_RENDERER
	#include <Jolt/Renderer/DebugRenderer.h>
#endif // JPH_DEBUG_RENDERER

JPH_NAMESPACE_BEGIN

class BoxShape;
class CapsuleShape;
class CollideShapeSettings;
class SphereShape;

/// 撞击破坏的「按形状对步进记录」（定义在 VoxelShape.cpp 顶部，这里只用来传指针）。
/// 逐格枚举里把相交格号 + 该格材质承压写进这条记录，步进后由上层按 body 读取。
struct StepPairRecord;

//////////////////////////////////////////////////////////////////////////////////////////
// ★★★ 提前判破：每步开始由 joltc 从 PhysicsSystem 注入的「体素叶子 → body」快照。
//
// Jolt 的 CollisionDispatch::sCollideShapeVsShape 只传 Shape* + 变换，没有 Body（碰撞查询
// 与刚体解耦）。要拿速度/质量，正解不是改 dispatch 全局签名，而是在步首把 Body 的
// 运动学量拷进来，窄相位按叶子指针 O(1) 查 —— 本结构就是那份快照，纯 POD。
//
// mKind 与 VxlImpactDestruction.ImpactListener.Classify 对齐：
//   0 = 未标记（不参与破坏）/ 1 = 地形区块 / 2 = 体素体 / 3 = 碎块。
//////////////////////////////////////////////////////////////////////////////////////////
struct VoxelStepBody
{
	const void *	mLeaf = nullptr;		// VoxelShape 叶子指针（索引键）
	const void *	mBody = nullptr;		// JPH_Body*，原样回传给 C# 构造 Body
	uint32			mBodyID = 0;
	uint16			mLeafIndex = 0;		// 叶子在根形状收集序列里的下标
	uint8			mKind = 0;
	uint8			mIsDynamic = 0;
	float			mVel[3] = { 0.0f, 0.0f, 0.0f };
	float			mInvMass = 0.0f;
	float			mRestitution = 0.0f;
};

/// 提前判破的判定口径，逐项对齐 VxlImpactDestruction.ImpactListener::Handle。
struct VoxelStepBreakConfig
{
	float	mQueueFloor = 0.0f;			// 排队门槛（N·s）
	float	mMinImpactSpeed = 0.0f;		// Handle 里的原值，native 同样乘 0.2
	uint8	mStrengthGate = 1;			// 0 = 跳过「冲量 > Σ承压」判据
	uint8	mAllowDebrisToBreak = 0;
	uint8	mEnabled = 0;				// 总开关（EnableBreak / 破坏系统未启用时置 0）
};

/// 一条「本步已判破」记录。破帧不产出接触流形，C# 步后扫这张表补成 PairEvent，
/// 走原来那条挖洞 / 碎块 / 反向冲量链路。Normal = 全局轴，Point = 接触区中心。
struct VoxelStepBreakRecord
{
	const void *	mBody1 = nullptr;
	const void *	mBody2 = nullptr;
	uint32			mBodyID1 = 0;
	uint32			mBodyID2 = 0;
	float			mImpulse = 0.0f;
	float			mNormal[3] = { 0.0f, 0.0f, 0.0f };
	float			mPoint[3] = { 0.0f, 0.0f, 0.0f };
	float			mVel1[3] = { 0.0f, 0.0f, 0.0f };	// 撞前线速度（反向冲量的方向参照）
	float			mVel2[3] = { 0.0f, 0.0f, 0.0f };
	float			mVelPoint1[3] = { 0.0f, 0.0f, 0.0f };	// 撞前接触点速度 v+ω×r（步进前测！C# 冲量上限的"接近速度"必须用它，Flush 时现查读到的是求解器刹过车的残余）
	float			mVelPoint2[3] = { 0.0f, 0.0f, 0.0f };
	float			mInvMass1 = 0.0f;
	float			mInvMass2 = 0.0f;
	uint8			mBreak1 = 0;
	uint8			mBreak2 = 0;
	uint8			mKind1 = 0;
	uint8			mKind2 = 0;
	// ★ 判破同一步就把该 body 对的格号抄进来（见 sFillBreakRecordCells）：
	//   格号本来就是这次窄相位逐格遍历算出来的，抄一遍 = 一次 memcpy，
	//   省掉读侧「按 body 对反查 leaf pair 表」那层间接（查不到就整对丢格）。
	//   偏移是 native 池内下标，C# 按 (off, cnt) 直接切数组。
	float			mStrengthA = 0.0f;		// A（= mBodyID1 侧）Σ承压
	float			mStrengthB = 0.0f;
	uint32			mCellOffA = 0;
	uint32			mCellCntA = 0;
	uint32			mCellOffB = 0;
	uint32			mCellCntB = 0;
};

/// 构造 VoxelShape 的设置对象（"未烹调"的体素形状描述）。
///
/// 体素形状是一个规则的立方体素网格。形状**不拷贝**也**不拥有**体素数据：在形状存活期间，调用方必须保证这块
/// 缓冲区一直有效、地址不变、长度不变。
///
/// ★ **存储格式 = 占用位图，1 bit / 体素**（取代早先的 1 字节/体素；字节里的"材质"已经移到按 chunk 的材质图上）。
///   数据是一串 uint64：**一个 uint64 = 一个 4x4x4 子块 = 64 格**，正好一位一格。
///   - 位序：`bit = (x&3) | ((y&3)<<2) | ((z&3)<<4)`（= sGetSubChunkBit，x 占最低位）
///   - 字序：`word = (x>>2) + (y>>2) * texelsX + (z>>2) * texelsX * texelsY`，texelsX = ceil(sizeX / 4)
///   - 一个 chunk（8x8x8）正好是 2x2x2 个这样的字。
///   "一个字 = 一个 4x4x4 子块"这个粒度不是随手选的，它是同一个东西的三重身份：一个 64 位机器字 /
///   窄相位跳过空区的原子单位 / **渲染侧那张 3D 纹理的一个像素**（4 个 16 位通道凑一个 64 位像素）。
///   物理和渲染因此可以直接共用同一块缓冲区，见下面的硬约束 1。
///   ⚠ 材质不占体素位：材质是每个 8x8x8 chunk 一个 16 位编号，单独一张图。
///
/// 形状的局部原点位于网格中心，所以局部包围盒的尺寸是
/// (sizeX * voxelSize, sizeY * voxelSize, sizeZ * voxelSize)，即局部坐标范围是 ±0.5 * size * voxelSize。
///
/// 因为每次碰撞查询都直接读取体素数据，所以可以在刚体存活期间就地增删体素：既不需要重建形状，也不需要重建
/// 碰撞体，而重建碰撞体通常是可破坏体素世界里最贵的一步。修改数据之后调用 VoxelShape::Recalculate() 刷新缓存
/// 的质量属性；如果包围盒发生了变化，再用 BodyInterface::NotifyShapeChanged 通知刚体。
///
/// 注意：体素形状不支持二进制序列化 —— 它不拥有体素数据，把"数据指针"存进流里没有意义。
class JPH_EXPORT VoxelShapeSettings final : public ShapeSettings
{
public:
	JPH_OVERRIDE_NEW_DELETE

	/// 默认构造函数
							VoxelShapeSettings() = default;

	/// 构造一个 sizeX * sizeY * sizeZ 个体素、每格 voxelSize 米、占用位图取自 inOccupancy 的设置
							VoxelShapeSettings(int inSizeX, int inSizeY, int inSizeZ, float inVoxelSize, const uint64 *inOccupancy, float inDensity = 1000.0f) :
		mSizeX(inSizeX),
		mSizeY(inSizeY),
		mSizeZ(inSizeZ),
		mVoxelSize(inVoxelSize),
		mOccupancy(inOccupancy),
		mDensity(inDensity)
	{
	}

	/// 见 ShapeSettings::Create
	virtual ShapeResult		Create() const override;

	int						mSizeX = 0;						///< 沿 X 轴的体素数量
	int						mSizeY = 0;						///< 沿 Y 轴的体素数量
	int						mSizeZ = 0;						///< 沿 Z 轴的体素数量
	float					mVoxelSize = 0.0f;				///< 单个体素的边长（米）
	const uint64 *			mOccupancy = nullptr;			///< 占用位图：1 bit/体素，一个 uint64 = 一个 4x4x4 子块（不拥有所有权）
	float					mDensity = 1000.0f;				///< 密度（kg/m^3），用来算质量和转动惯量
	RefConst<PhysicsMaterial> mMaterial;					///< 碰撞材质
};

/// 由立方体素网格构成的碰撞体。
///
/// **这是一个非凸形状**：它注册成自定义形状 EShapeType::User1 / EShapeSubType::User1（而不是"用户自定义凸
/// 形状" UserConvex1）。窄相位按**逐格**的方式求接触，所以凹的体素数据会按"画出来的样子"参与碰撞 ——
/// 墙上的窗户可以穿过去、挖出来的隧道是真正的隧道、倒塌的楼房会散架而不是变成一个实心大块。
/// 如果对体素求凸包（上一版实现），洞会被填平，上述行为全部失效。
///
/// 关键实现点（这三条是硬约束，改代码时不要破坏）：
///
/// 1. **绝不拷贝体素数据**。形状只持有调用方那张占用位图的裸指针（mOccupancy），不复制、不拥有。
///    Unity 侧渲染和物理共用同一份数据；一旦复制，内存直接翻倍 —— 对大世界来说这是不可接受的。
///    Recalculate() 算出来的只是一小撮统计量，不是数据副本。
/// 2. **绝不为单个体素创建形状对象**。整个类里没有任何一处 `new BoxShape` 是按体素来的。
///    - 体素 vs 体素走的是一条**手写的窄相位**（sCollideVoxelGrids）：直接比较两个格子盒的重叠，
///      不查碰撞分发表、不构造任何形状对象、不做 GJK/EPA。
///    - 其他形状（Sphere / Box / Capsule / Mesh / ...）撞上来时，所有格子共用**同一个**进程级单位盒子
///      （sGetUnitBox()，边长 1、中心在原点、凸半径 0）；沿 X 连续的实心格合并成一根进程级拉伸盒
///      （sGetUnitStretchedBox）。每格只是"缩放 + 平移"一下，没有任何一格拥有自己的形状对象。
/// 3. **只算重叠部分的体素**。窄相位只遍历"两个形状包围盒重叠区"里的实心格（sVisitSolidVoxelsInBox），
///    用两级跳过空区域：一个 4x4x4 子块（= 占用位图里的一个字）为空就一次跳过 64 格，一行里连续的
///    4 格（= 字里的一个 nibble）为空再跳 4 格。**这两级读的就是占用位图本身**，没有第二份索引
///    （早先的 mChunkMasks 已删除）⇒ 不会出现过期索引导致漏碰撞。所以与一面墙碰撞的开销和地图多大无关，
///    只与重叠区里的实心格数量有关（见 UnitTests 里的 VoxelShapeQueryScaling）。
///
/// 另外两个接口约定：
///
/// - **SubShapeID 编码体素坐标**（见 EncodeSubShapeID / DecodeSubShapeID），破坏系统据此定位被击中的格子。
/// - **质量属性是缓存值**。碰撞查询读的是实时体素数据，但质量/惯量只在 Recalculate() 时才重算，所以
///   就地删体素后刚体的行为会立刻变化，而质量要等下一次 Recalculate() 才更新。
class PhysicsSystem;									///< 前向声明：sInstallMaterialCombine 的参数（避免头文件依赖整个 PhysicsSystem）

/// 体素材质：带**摩擦 / 弹性 / 破坏强度**的 PhysicsMaterial 子类。
///
/// ★ 为什么必须自己定义：Jolt 的 PhysicsMaterial 基类**不含**摩擦和弹性 —— 那两个量在
///   Body 上（Body::GetFriction / GetRestitution），而一个地形区块是**一个** Body ⇒
///   光靠 Body 只能给整块地形一个摩擦值，做不到"冰面滑、沙地涩"。
///   解法：把摩擦/弹性挂在材质上，再由 PhysicsSystem 的 CombineFriction /
///   CombineRestitution 回调读取 —— 那两个回调**能拿到 SubShapeID**，而体素形状的
///   SubShapeID 里就编码了体素坐标（见 VoxelShape::sInstallMaterialCombine）。
class VoxelMaterial final : public PhysicsMaterial
{
public:
	JPH_OVERRIDE_NEW_DELETE

	float					mFriction = 0.5f;				///< 摩擦系数（0 = 绝对光滑）
	float					mRestitution = 0.0f;				///< 弹性（0 = 完全不弹）
	/// 破坏强度：**一格**该材质能承受的冲量（N·s）。破坏系统在逐格遍历里把它累加，
	/// 得到「这一片接触区总共能顶住多少冲量」，再和外来的碰撞冲量比 ⇒ 整面承压不破坏、
	/// 只剩一两颗尖牙时照旧磕掉。数据来源 = Unity 侧 VxlMaterialTable.ExportPhysics()。
	float					mStrength = 150.0f;
};

/// 逐体素材质的档位表（与 C# 侧 VxlMaterialStore 的 kWidth / kTableCap / kTableWords 严格一致）
///   code 0 = 1 种（无编号数组） / 1 = 1bit / 2 = 2bit / 3 = 4bit / 4 = 16bit 直存（无索引表）
static constexpr uint		kVoxelMatWidth[5] = { 0, 1, 2, 4, 16 };
static constexpr uint		kVoxelMatTableCap[5] = { 1, 2, 4, 16, 0 };
static constexpr uint		kVoxelMatTableWords[5] = { 1, 1, 1, 4, 0 };

class JPH_EXPORT VoxelShape final : public Shape
{
public:
	JPH_OVERRIDE_NEW_DELETE

	// TireShape::sRegister 需要调用 sCollideTireVsVoxel（私有分派函数）
	friend class TireShape;

	/// 默认构造函数（供 ShapeFunctions::mConstruct 使用，之后必须调用 Recalculate()）
							VoxelShape() :
		Shape(EShapeType::User1, EShapeSubType::User1)
	{
	}

	/// 从设置构造
							VoxelShape(const VoxelShapeSettings &inSettings, ShapeResult &outResult);

	/// 便捷构造函数：直接给出网格尺寸、体素边长和占用位图
							VoxelShape(int inSizeX, int inSizeY, int inSizeZ, float inVoxelSize, const uint64 *inOccupancy, float inDensity = 1000.0f);

	/// 沿 X / Y / Z 轴的体素数量
	int						GetSizeX() const						{ return mSizeX; }
	int						GetSizeY() const						{ return mSizeY; }
	int						GetSizeZ() const						{ return mSizeZ; }

	/// 单个体素的边长（米）
	float					GetVoxelSize() const					{ return mVoxelSize; }

	/// 占用位图（不拥有所有权）：1 bit/体素，**一个 uint64 = 一个 4x4x4 子块**
	const uint64 *			GetOccupancy() const					{ return mOccupancy; }

	/// 占用位图沿 X / Y 轴的 texel 数（= ceil(size / 4)）。渲染侧那张 3D 纹理的分辨率就是这两个值。
	int						GetTexelsX() const						{ return mTexelsX; }
	int						GetTexelsY() const						{ return mTexelsY; }

	/// 体素数据的版本号：每次 Recalculate() 都换一个新的**全局唯一**值。除了让缓存的调试几何失效，
	/// 它也是按版本号缓存的东西的键的一部分 —— 数据改过以后旧值自动对不上。
	uint					GetVoxelDataVersion() const				{ return mVersion; }

	/// 格 (x, y, z) 在占用位图里的**字下标**（= 它所属 4x4x4 子块的编号）
	inline int				GetTexelIndex(int inX, int inY, int inZ) const
	{
		return (inX >> cSubChunkShift) + (inY >> cSubChunkShift) * mTexelsX + (inZ >> cSubChunkShift) * mTexelPlane;
	}

	/// ★ 按 texel 下标读占用字的**唯一入口**（全形状读路径都收敛到这里）。
	///   inIdx 必须在 [0, mTexelsX*mTexelsY*ceil(mSizeZ/4)) 内（调用方保证，与 GetTexelIndex 同源）。
	inline uint64			GetWordAt(int inIdx) const
	{
		return mOccupancy[inIdx];
	}

	/// 读取格 (x, y, z) 所在的整个 64 位字（= 它的 4x4x4 子块）。越界一律返回 0（= 视为空）。
	/// 遍历时用它一次拿到 64 格的占用情况，比逐格 IsSolid 便宜得多。
	inline uint64			GetWord(int inX, int inY, int inZ) const
	{
		if (inX < 0 || inX >= mSizeX || inY < 0 || inY >= mSizeY || inZ < 0 || inZ >= mSizeZ)
			return 0;
		return GetWordAt(GetTexelIndex(inX, inY, inZ));
	}

	/// 该格是否为实心（越界一律视为空）
	inline bool				IsSolid(int inX, int inY, int inZ) const
	{
		return (GetWord(inX, inY, inZ) >> sGetSubChunkBit(inX, inY, inZ)) & 1;
	}

	/// 读取一格：true = 实心，false = 空。越界一律返回 false。（等价于 IsSolid，名字更直白）
	inline bool				GetSolid(int inX, int inY, int inZ) const
	{
		return IsSolid(inX, inY, inZ);
	}

	/// 该格是否是**表面格**：实心且 6 个邻居不全实心（至少一张暴露面）。
	/// 读表面位图缓存（EnsureDerived 里建、sApplyVoxelEdit 增量维护）；缓存未建时返回 false。
	/// 只在 sInteriorSkipPairs == 2 的"表面枚举"路径上使用，那条路径必已 EnsureDerived。
	/// ★ 调用方保证坐标在网格内（先过 IsSolid），这里不做越界检查。
	inline bool				IsVoxelSurface(int inX, int inY, int inZ) const
	{
		return (mSurfaceBits[GetTexelIndex(inX, inY, inZ)] >> sGetSubChunkBit(inX, inY, inZ)) & 1;
	}

	/// 设置一个格：inSolid = true 实心 / false 空。越界坐标会被忽略。
	///
	/// 这会**立即**改变碰撞几何 —— 窄相位每次查询都直接读占用位图，所以写入之后不需要重建形状或刚体。
	/// 但它**不会**刷新任何派生缓存（实心格计数、实心包围范围、质量属性）：
	/// 改完体素要刷新时，用 UpdateSolid()（增量，O(1)，推荐）或 Recalculate()（全量，O(网格体积)）。
	///
	/// 形状不拥有体素数据，所以这里写的是调用方的缓冲区（指针成员是 const 的，内部做一次 const_cast）。
	/// 这里也是 const 成员，与 Recalculate() 保持一致的语义：破坏系统可以在 const 形状上改体素。
	inline void				SetSolid(int inX, int inY, int inZ, bool inSolid) const
	{
		if (inX < 0 || inX >= mSizeX || inY < 0 || inY >= mSizeY || inZ < 0 || inZ >= mSizeZ)
			return;
		uint64 &word = const_cast<uint64 *>(mOccupancy)[GetTexelIndex(inX, inY, inZ)];
		uint64 bit = uint64(1) << sGetSubChunkBit(inX, inY, inZ);
		if (inSolid)
			word |= bit;
		else
			word &= ~bit;
	}

	/// 体素中心相对于形状原点（= 网格中心）的坐标
	inline Vec3				GetVoxelCenter(int inX, int inY, int inZ) const
	{
		return Vec3(
			(inX + 0.5f) * mVoxelSize - mHalfExtent.GetX(),
			(inY + 0.5f) * mVoxelSize - mHalfExtent.GetY(),
			(inZ + 0.5f) * mVoxelSize - mHalfExtent.GetZ());
	}

	/// 实心体素的数量（缓存值，只有 Recalculate() 之后才是最新的）
	/// 实心体素数量。**第一次调用会触发惰性统计**（见 EnsureDerived），静态形状通常没人问，所以永远不会算。
	uint					GetNumSolidVoxels() const				{ EnsureDerived(); return mNumSolidVoxels; }

	/// 实心格包围范围的轴下标。**没做过惰性统计时返回整张网格**（不触发扫描）—— 它只用于剪枝，宽一点只影响速度。
	int						GetSolidMin(int inAxis) const			{ return mDerivedValid? mSolidMin[inAxis] : 0; }

	/// 实心格统计（实心包围范围 / 格数 / 质量属性 / 质心累加）是否已经算过。
	/// 未算过时 GetSolidMin/Max 回退成整网格 ⇒ 基于"实心包围盒"的启发式不可信。
	bool					sIsDerivedValid() const					{ return mDerivedValid; }
	int						GetSolidMax(int inAxis) const			{ return mDerivedValid? mSolidMax[inAxis] : GetAxisSize(inAxis) - 1; }

	/// **实心体素的质量质心**（重心），相对形状原点（= 网格中心）的坐标；一个实心格都没有时返回 0。
	///
	/// ★★ 与 Shape::GetCenterOfMass() 的区别（很重要，别当成同一个东西）：
	///   - Shape::GetCenterOfMass() 是 Jolt 的"形状声明的重心偏移"。VoxelShape 覆写它并返回
	///     mCenterOfMass（默认 Vec3::sZero() = 网格中心，可由 SetCenterOfMass() 改），而
	///     mMassProperties.mInertia 是**绕网格中心**算的（Recalculate() 里用 GetVoxelCenter() 做平行轴定理）。
	///   - 本函数返回的是**真实的质量质心**：所有实心格（体积相同 ⇒ 质量相同）格心坐标的平均值。
	///     几何不对称的模型（一侧实、一侧空）会明显偏离网格中心。
	///
	/// ★ 这个值**不参与任何物理计算**：物理重心用的是 SetCenterOfMass() 设定的值（默认 0 = 网格中心）。
	///   它的用途是**可视化 / 分析** —— 例如在编辑器里把质心画出来，作为 SetCenterOfMass() 的入参参考。
	/// ★★ 因此**不在 Recalculate() 里逐格累加**（那是每格一次 GetVoxelCenter + 3 次 double 加法；
	///   128³ / 78 万实心格的块实测让 Recalculate 慢 ~10%），而物理根本不用这个值。
	///   改成**按需计算 + 缓存**：第一次调用时顺带做一次惰性统计（EnsureDerived），之后直接返回缓存，
	///   直到 Recalculate() / UpdateSolid() 把它作废。
	/// ★ 累加量（Σ 格心坐标）与实心格数、惯量、实心包围范围**在同一趟扫描里**一起算完（见 EnsureDerived）：
	///   那里的内层循环已经对"每条轴上每个取值"做了 popcount，顺手乘上坐标即可，边际成本为 0；
	///   而旧实现在这里另起了一遍三重循环逐格 IsSolid（128³ 要问 200 万次，其中绝大多数是空格）。
	///   增量编辑（UpdateSolid）沿用与惯量相同的差值维护。
	Vec3					GetMassCenter() const;

	/// 让所有派生缓存失效（实心体素数量、实心包围范围、质量属性、质心累加、调试几何、数据版本）。
	/// 在就地修改体素数据之后必须调用。
	///
	/// ★★ 它**自己不扫描任何体素**：派生量改为惰性统计（EnsureDerived()），只有真正被问到才扫一遍。
	///   地形区块是静态体，质量和惯量不参与求解 ⇒ 建区块时这里只走一次几何常量，成本与体积无关。
	///
	/// 注意这个函数是 **const** 的：碰撞查询可以在 const 形状上刷新缓存，所以破坏系统不需要拿到非 const 形状。
	/// 为此下面所有缓存成员都是 mutable。
	void					Recalculate() const;

	/// 就地修改**一个**格，并**增量**维护所有派生缓存（实心格计数、实心包围范围、质量属性、
	/// 数据版本）—— 破坏 / 放置体素应该用这个，而不是 SetSolid() + Recalculate()。
	///
	/// 代价与网格尺寸**无关**，而 Recalculate() 是 O(网格体积) 的线性扫描。占用位图那一位就是
	/// "这一格是否实心"，与邻居无关，所以是 O(1) 位操作；其余只有按差值更新的质量属性
	/// 和只在实心时才扩的包围范围。
	///
	/// 与 SetSolid() / Recalculate() 的分工：
	///   - 只改位用 SetSolid()（或直接写缓冲区），**不刷新缓存**；
	///   - 改完要刷新：UpdateSolid()（增量，推荐）或 Recalculate()（全量，精确）。
	///
	/// ★ 唯一与 Recalculate() 不同的地方：实心包围范围（mSolidMin/mSolidMax）**只扩不缩** —— 删除体素
	///   造成的收缩要等下一次 Recalculate() 才精确。它是遍历范围的**保守上界**（只会让遍历多走几格，
	///   不会漏格、不影响任何查询结果）。全部实心格被删光时会重置成与 Recalculate() 相同的空状态。
	/// ★ 实心性没变（写入的值与原来相同）时直接返回，不做任何缓存更新，也不换数据版本。
	/// ★ 线程：与 Recalculate() 一样，**不要在别的线程正在查询同一个形状时调用**。
	void					UpdateSolid(int inX, int inY, int inZ, bool inSolid) const;

	/// UpdateSolids() 的一项编辑
	struct SolidEdit
	{
		int					mX;
		int					mY;
		int					mZ;
		bool				mSolid;
	};

	/// 批量版 UpdateSolid()：逐项做增量维护，但**只在最后统一换一次数据版本**（边缘格缓存的失效与
	/// 调试几何失效都只做一次）。破坏一片体素时用这个比逐格调用 UpdateSolid() 更省。
	/// 同一个格子在一批里出现多次是允许的（按顺序依次生效）。
	void					UpdateSolids(const SolidEdit *inEdits, int inCount) const;

	/// ★★★ 按 16³ chunk 位图批量清空体素（破坏挖格专用，位运算同步物理形状）。
	/// 位图布局与 mOccupancy **完全相同**：1 字 = 4³ 格，字下标 = (x>>2) + (y>>2)*4 + (z>>2)*16，
	/// bit = (x&3)|((y&3)<<2)|((z&3)<<4) —— C# 侧 chunk 的占用位图可直接传入，不需要任何重排。
	/// 维护与 UpdateSolid() 同口径的全部增量数据（实心/分层计数、紧界、表面位图、质量属性），
	/// 但**紧界每 8³ chunk 只重扫一次、数据版本整批只换一次** ⇒ 挖一片体素比逐格 UpdateSolid 快一个量级。
	/// chunk 必须整块落在网格内，否则返回 uint(-1)（调用方回退逐格路径）。
	/// \return 实际清掉的体素数（位图里本来已经是空的不计）
	uint					ApplyCarveBitmap(int inBaseX, int inBaseY, int inBaseZ, const uint64 *inBits) const;

	/// 重扫单个 8³ chunk 的紧界（min/max）—— 增量编辑复用（与 sApplyVoxelEdit 同一份实现）
	void					sRescanChunkTight(size_t inChunkIdx) const;

	/// ★ 增量收缩单个 8³ chunk 的紧界（ApplyCarveBitmap 专用）：挖格只会让紧界收缩，
	///   且只有「被挖格落在当前紧界面上」的那一轴才可能变 ⇒ 未触及的轴一个格都不扫，
	///   触及的轴从旧界面开始逐层找新界（查的是已清掉被挖位的占用位图，找到即停）。
	///   inRemovedWords = 本 chunk 被挖格，8 个 word（i = lx + ly*2 + lz*4，每 word 覆盖
	///   4³ 格、位序同占用位图）；为 nullptr 时退回 sRescanChunkTight 全扫。
	void					sShrinkChunkTight(size_t inChunkIdx, const uint64 *inRemovedWords) const;

	/// ★ 从 mChunkTight 精确重合成实心格包围范围 mSolidMin/mSolidMax（O(chunk 数)，与体素数无关）。
	///   ApplyCarveBitmap 挖格后必须调用：这个范围是窄相位遍历框 sSolidAABBWorld / sGetCellRange
	///   与 4³ 记账范围的唯一来源，「只扩不缩」会让挖空的形状继续用整网格大小的实心盒和地形相交。
	///   \return false = 已经全空（写出与 Recalculate() 相同的哨兵）
	bool					sRefreshSolidBounds() const;

	/// 把一个体素坐标编码进 SubShapeID（低若干位是 X，然后是 Y，最后是 Z）。
	/// 每个轴需要多少位由网格尺寸决定（见 sGetBitsForSize）。
	SubShapeIDCreator		EncodeSubShapeID(const SubShapeIDCreator &inCreator, uint inX, uint inY, uint inZ) const
	{
		return inCreator.PushID(inX, mBitsX).PushID(inY, mBitsY).PushID(inZ, mBitsZ);
	}

	/// EncodeSubShapeID 的逆运算
	void					DecodeSubShapeID(const SubShapeID &inSubShapeID, uint &outX, uint &outY, uint &outZ) const
	{
		SubShapeID remainder = inSubShapeID;
		SubShapeID shifted;
		outX = remainder.PopID(mBitsX, shifted); remainder = shifted;
		outY = remainder.PopID(mBitsY, shifted); remainder = shifted;
		outZ = remainder.PopID(mBitsZ, shifted);
	}

	// 见 Shape::GetLocalBounds
	virtual AABox			GetLocalBounds() const override
	{
		// 局部空间的原点是质心 ⇒ 盒心（网格原点）在 −mCenterOfMass 处
		if (mCenterOfMass == Vec3::sZero())
			return AABox(-mHalfExtent, mHalfExtent);
		return AABox(-mHalfExtent - mCenterOfMass, mHalfExtent - mCenterOfMass);
	}

	// 见 Shape::GetInnerRadius
	//
	// ★ CCD 的触发阈值 = mLinearCastThreshold(0.75) × GetInnerRadius()。返回 0 会让阈值变成 0
	//   ⇒ 所有 LinearCast 的体**每一步只要有位移就做一次 cast**（实测 24 块 8³ 落在平面上：
	//   静置段 28 → 493 µs/step、下落段 103 → 892 µs/step，8~18 倍）。
	//   体素网格的"安全半径"取一格厚：位移超过一格才可能跳过一层格子，
	//   于是只有 > 0.75 格/步（≈2.3 m/s @ 50 Hz）才做 cast，缓落/静置零成本。
	virtual float			GetInnerRadius() const override
	{
		return mVoxelSize;
	}

	// 见 Shape::GetMassProperties
	virtual MassProperties	GetMassProperties() const override
	{
		// 质量 / 惯量是惰性统计的：静态形状（地形区块）永远不会走到这里，也就不付任何代价
		EnsureDerived();
		if (mCenterOfMass == Vec3::sZero())
			return mMassProperties;

		// 惯量缓存（mInertiaDiag）是**绕网格中心**算的，而 Jolt 要的是绕质心 ⇒ 平行轴定理反着搬：
		//   I_ii(网格) = I_ii(质心) + m * (|c|^2 - c_i^2)   =>   I_ii(质心) = I_ii(网格) - m * (|c|^2 - c_i^2)
		//
		// ★★★ 必须**只搬对角元**，不能写成 `I -= m * (|c|^2 E - c c^T)`：
		//   统计只累加了对角元（mInertiaDiag 里没有 Σ ri*rj），所以 I(网格) 的非对角是 0。
		//   按完整矩阵减的话，减出来的非对角变成 **+m*ci*cj** —— 1 格体素（c = 3.5 格，m*ci*cj = 1.17e-2）
		//   比对角的 1.59e-4 大 73 倍，惯量张量随即变成不定式（主值 -1.15e-2 为负）
		//   ⇒ Jolt 拿到负的 invInertia ⇒ 求解器发散 ⇒ **碎块落地被弹飞**（1 格碎块 / 1 格柱子最明显，
		//   因为它们的 c 相对自身尺寸最大）。体素集合绕**自身质心**的乘积项本来就很小，这里按 0 处理。
		MassProperties mp = mMassProperties;
		Vec3 c = mCenterOfMass;
		Vec3 diag = mp.mInertia.GetDiagonal3() - mp.mMass * (Vec3::sReplicate(c.LengthSq()) - c * c);

		// 上面是两个大数相减小数（c 越大越夸张：1 格碎块是 148:1），浮点残差可能把某一轴压到 0 以下。
		// 夹到"单格惯量的千分之一"（单格绕自身 = m*vs^2/6），保证张量恒正定。
		float min_diag = 1.0e-3f * mp.mMass * Square(mVoxelSize);
		diag = Vec3::sMax(diag, Vec3::sReplicate(min_diag));

		mp.mInertia = Mat44::sZero();
		mp.mInertia.SetDiagonal3(diag);
		mp.mInertia.SetColumn4(3, Vec4(0, 0, 0, 1));
		return mp;
	}

	/// 把"质心变换"换成"网格变换"。
	///
	/// Jolt 契约是"形状局部空间的原点 = 质心"：Body 传进来的 inCenterOfMassTransform 原点在质心，
	/// 而本形状的网格盒心在 +GetCenterOfMass() 处（网格几何一直是以盒心为原点写的）。
	/// 所以凡是把世界（或局部点）映射到网格的地方，都要先把变换的原点搬回盒心。
	///
	/// ★ 用 PreTranslated 而不是直接改平移：Mat44::PreTranslated 是 `translation += Multiply3x3(v)`
	///   （Jolt/Math/Mat44.inl），即**在形状局部系里平移**、会跟着旋转走 —— 正是质心偏移要的语义。
	///   这与 Jolt 自己的 OffsetCenterOfMassShape 完全一致（它也是 `T.PreTranslated(-scale * offset)`）。
	/// ★ COM == 0（地形区块 / 绝大多数形状）时**原样返回**：热路径不多一次乘法、浮点结果逐位不变。
	JPH_INLINE Mat44		sToGrid(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale) const
	{
		return mCenterOfMass == Vec3::sZero()? inCenterOfMassTransform : inCenterOfMassTransform.PreTranslated(-inScale * mCenterOfMass);
	}

	// 见 Shape::GetCenterOfMass
	/// 物理质心：由 SetCenterOfMass() 显式设定，默认 Vec3::sZero() = 网格中心（形状原点）。
	/// 体素形状不拿逐格统计出的真实质心（GetMassCenter）当物理质心，那个只用于可视化 / 分析。
	virtual Vec3			GetCenterOfMass() const override
	{
		return mCenterOfMass;
	}

	/// 设置物理质心（相对形状原点 = 网格中心）。动态体素刚体（碎块）建体前调用一次：
	/// 传 `Vec3::sZero()` = 质心取网格中心（碎块网格紧贴实心包围盒 ⇒ 也是包围盒中心）。
	/// ★ 传非零之后，本形状**自己**负责 Jolt 的"局部原点 = 质心"契约：
	///   · 所有接收变换的入口把质心变换预平移 −scale*COM（见 sToGrid）；
	///   · GetLocalBounds() 平移 −COM；
	///   · 局部点 / 射线类入口（CastRay、GetSurfaceNormal）反向 +COM；
	///   · GetMassProperties() 用平行轴定理把惯量从盒心搬到质心。
	///   COM == 0 时以上全部走原路径、逐位不变。
	void					SetCenterOfMass(Vec3Arg inCenterOfMass) const
	{
		mCenterOfMass = inCenterOfMass;
	}

	/// ★ 把物理质心设为**当前实心包围盒的中心**（挖格后动态碎块重算支点用）。
	///   不逐体素累加：紧界从 mChunkTight（每个 8³ chunk 的精确紧界，编辑路径一直在
	///   增量维护）合成，O(chunk 数) 几千次整型比较，与体素数无关。
	///   \return true = 已设置；false = 没有实心格（质心保持原值）。
	bool					SetCenterOfMassToSolidBounds() const;

	/// 声明"本网格在 ±X / ±Z 四个水平面方向上是**延续到邻区块的**"（地形区块专用）。
	///
	/// ★★ 为什么需要它：地形是一大片**相邻 VoxelShape 拼**出来的，每个区块自己并不知道隔壁有什么。
	///   窄相位把这样的一个区块当成独立的 8 m 大盒来算 SAT 轴（见 VoxelShape.cpp 的 sObbMinSeparationAxis），
	///   而"最小行程"总是把小物体推向**离它最近的那个面** —— 物体停在区块侧壁附近时，那个面就是区块的
	///   假边界。于是：
	///     * 静置时 ⇒ 整片接触的法线是纯水平的 ⇒ 物体被横向推、跨过缝进隔壁区块又被反向推回（左右摇滚）；
	///     * 埋进地形时 ⇒ 应该往上顶，却给了水平轴 ⇒ 净推力互相抵消，物体卡在穿透位置抖动（"推不开"）。
	///   标了延续之后，±X / ±Z 不再是合法出口（那边还有地形），候选只剩垂直方向 ⇒ 两种情况都回到正解。
	///
	/// 这是一个**形状自身的固有属性**（"这块体素是一片连续地形的一部分"），跟 shared_ptr 无关，
	/// 所以 setter 是 const 且要 ++mVersion 让一切按版本号缓存的东西失效。
	void					SetBorderContinues(bool inContinues) const
	{
		mBorderContinues = inContinues;
		++mVersion;
	}

	bool					GetBorderContinues() const
	{
		return mBorderContinues;
	}

	/// mBorderContinues 对应的轴掩码：bit k = 第 k 条网格轴（0=X, 1=Y, 2=Z）那边是延续的。
	/// Y 方向**不算延续** —— 地形在垂直方向有真实边界（上方是天空、下方是世界底），
	/// 而且它必须是候选，否则这种 pair 一根候选轴都不剩。
	uint					GetContinuousMask() const
	{
		return mBorderContinues? (1u | 4u) : 0u;
	}

	// 见 Shape::GetSubShapeIDBitsRecursive
	virtual uint			GetSubShapeIDBitsRecursive() const override
	{
		return mBitsX + mBitsY + mBitsZ;
	}

	// ---- 逐体素材质 ----
	// ★★ **形状自己持有一份拷贝**（与 mOccupancy 那条"借用"约定不同，故意的）：
	//   调用方那份（Unity 的 VxlMaterialStore）会因为**扩容 / 压实**而换数组或重排，
	//   而物理读材质发生在求解 job 里（多线程）。借裸指针就要求"调用方在任何时刻改数据
	//   都必须精确地同步给形状"，这个前提在编辑路径上根本保证不了 —— 实际后果是
	//   use-after-free（GC 回收掉已解 pin 的旧数组）⇒ 进程直接消失，没有托管异常可抓。
	//   拷进来之后形状只碰自己的内存，调用方随便改、随便丢，**不可能再读到野地址**。
	//   代价 = 每个形状多一份 header + 记录池（实测 ~5 KB / 64×56×64 区块，
	//   远小于同区块的占用位图 NativeArray），换来的是崩溃类问题整类消失。
	// ★ 位序与 C# 的 VxlMaterialStore、shader 的 VxlMaterialAt **完全一致**。
	// ★ 两份数组都非空时 GetMaterial() 才走逐格；否则退回整形状一个 mMaterial。
	// ★★ 长度（headerCount / dataWords）一并拷下来做越界检查：一旦两侧布局有任何错位，
	//    退化成"这一格取不到材质 ⇒ 返回 0 ⇒ 用形状默认材质"，**永不越界读**。
	//    调用时机约定：**只在物理步进之外**（主线程）调用，与 PhysicsSystem::Update 不重叠。
	void					SetMaterialData(const uint32 *inHeader, uint inHeaderCount,
											const uint64 *inData, uint inDataWords)
	{
		if (inHeader == nullptr || inData == nullptr || inHeaderCount == 0 || inDataWords == 0)
		{
			mMaterialHeader.clear();
			mMaterialData.clear();
			return;
		}
		// resize 只改长度、**不缩容量**（见 Jolt Array::reserve）⇒ 稳定后不再分配。
		mMaterialHeader.resize(inHeaderCount);
		memcpy(mMaterialHeader.data(), inHeader, size_t(inHeaderCount) * sizeof(uint32));
		mMaterialData.resize(inDataWords);
		memcpy(mMaterialData.data(), inData, size_t(inDataWords) * sizeof(uint64));
	}

	/// 是否挂了逐体素材质数据
	bool					HasMaterialData() const						{ return !mMaterialHeader.empty() && !mMaterialData.empty(); }

	/// 取格 (x, y, z) 的**全局材质编号**（两级：编号位流 → 索引表 → 方块编号）。
	/// 没有材质数据、越界、或该格没材质 ⇒ 返回 0（= 用形状的默认材质）。
	inline uint				GetMaterialId(int inX, int inY, int inZ) const
	{
		if (mMaterialHeader.empty() || mMaterialData.empty())
			return 0;
		// ★ 每次进来取一次本地指针/长度（都是自己的内存 ⇒ 永不过期）
		const uint32 *header = mMaterialHeader.data();
		const uint64 *data = mMaterialData.data();
		uint header_count = uint(mMaterialHeader.size());
		uint data_words = uint(mMaterialData.size());
		if (inX < 0 || inX >= mSizeX || inY < 0 || inY >= mSizeY || inZ < 0 || inZ >= mSizeZ)
			return 0;

		// 8³ chunk 下标（与 C# 的 ChunkIndexOf 同一公式）
		int chunks_x = (mSizeX + 7) >> 3;
		int chunks_y = (mSizeY + 7) >> 3;
		int ci = (inX >> 3) + (inY >> 3) * chunks_x + (inZ >> 3) * chunks_x * chunks_y;

		// ★ header 越界 / 档位非法（code 5..7）⇒ 取不到材质，返回 0。**不读内存**
		if (uint(ci) >= header_count)
			return 0;

		uint32 h = header[ci];
		uint base_w = h & 0x000FFFFFu;
		uint code = (h >> 20) & 7u;
		if (code > 4)
			return 0;

		// 索引表第 i 项（16 bit）。★ 每次读之前查字数：base_w 来自 header，可能指向池外
		// （两侧布局错位的唯一症状就是它）⇒ 越界一律当"没材质"，绝不解引用。
		auto table = [data, data_words, base_w](uint inIndex) -> uint
		{
			uint bit = base_w * 64u + inIndex * 16u;
			uint wi = bit >> 6;
			if (wi >= data_words)
				return 0;
			return uint((data[wi] >> (bit & 63)) & 0xFFFFu);
		};

		// code 0：没有编号数组，整块就是一种材质 ⇒ 直接读表[0]
		if (code == 0)
			return table(0);

		uint w = kVoxelMatWidth[code];
		uint tab_w = kVoxelMatTableWords[code];

		// chunk 内序号：x 占最低 3 位（与 C# 的 LocalIndex 一致）
		uint k = uint(inX & 7) | (uint(inY & 7) << 3) | (uint(inZ & 7) << 6);
		uint bit = k * w;

		// 位宽恒为 2 的幂且 ≤ 16 ⇒ 一个编号**永不跨 16 位通道**，也不会跨 64 位字
		uint wi = base_w + tab_w + (bit >> 6);
		if (wi >= data_words)
			return 0;
		uint num = uint((data[wi] >> (bit & 63)) & ((uint64(1) << w) - 1));

		if (code == 4)									// 直存：编号就是全局索引
			return num;
		if (num >= kVoxelMatTableCap[code])
			return 0;
		return table(num);
	}

	/// 填全局材质表（按方块编号，0 = 空）：摩擦 / 弹性。**所有 VoxelShape 共用一份**
	/// ⇒ 每个形状零额外内存。数据来源是 Unity 侧 VxlMaterialTable.ExportPhysics()。
	///
	/// ★ **写时复制**：内部新建一张表、填好之后原子发布，读侧（窄相位的 CombineFriction /
	///   CombineRestitution 回调，跑在多个 worker 线程上）拿到的永远是"一张完整的表"的指针。
	///   所以本函数**可以**在物理步进期间调用（进关卡 / 改材质配置），不需要先停 PhysicsSystem。
	///   旧表不释放（一张表 256 项 × 24 字节 ≈ 6 KB，换表频率是"进关卡"级别），这样上层已经拿到的
	///   `const PhysicsMaterial *` 永远不会变成野指针。
	/// ★ **内容相同则直接返回**（不分配、不换指针）。这一条是为"体素随时增删"准备的：上层很容易
	///   写成"改完方块就把整表重导一遍"，那种调用绝大多数时候内容没变；没有这条短路的话，
	///   每次编辑都会漏一张 6 KB 的旧表。顺带让 GetMaterial() 的返回地址保持稳定。
	/// ★ 注意它和**体素增删**是两条独立的链路：增删体素（UpdateSolid / UpdateSolids）不碰这张表，
	///   只有"编号 → 摩擦/弹性的映射"本身变了才需要调用本函数。
	static void				sSetMaterialTable(const float *inFriction, const float *inRestitution, const float *inStrength, int inCount);

	/// 取全局材质表里第 inId 号材质（越界会绕回 0）
	static const VoxelMaterial *sGetVoxelMaterial(uint inId);

	/// ★ 把"按体素材质取摩擦/弹性"的组合回调装进 ioSystem。
	///   Jolt 默认只用 Body 上的摩擦/弹性（一个刚体一个值），装上之后：
	///     摩擦 = sqrt(材质1.摩擦 * 材质2.摩擦)   弹性 = max(弹性1, 弹性2)   （与默认组合规则同形）
	///   非体素形状 / 没有材质数据的一方仍退回 Body 的值 ⇒ 与旧行为兼容。
	static void				sInstallMaterialCombine(PhysicsSystem &ioSystem);

	/// 该 SubShapeID 指向的体素的**破坏强度**（N·s，一格）。
	/// 没有逐体素材质数据时返回全局表 0 号的强度（= 默认强度，不是 0 —— 恒 0 会让
	/// 「任何冲量都能破坏」的判据失效）。
	float					GetContactStrength(const SubShapeID &inSubShapeID) const;

	/// 同 GetContactStrength，但直接给**格号**：逐格枚举里 x/y/z 本来就在手上，
	/// 不必先 EncodeSubShapeID 再 Decode 回来（每格省两次打包/解包）。
	float					GetContactStrengthAtCell(int inX, int inY, int inZ) const;

	/// ★★★ 撞击破坏的判据/格号来源（**物理步进那条通道**）：窄相位逐格遍历时，
	/// 把每对相交体素记录到**按形状对存放**的步进表里 —— 格号（体素本地，编码
	/// <c>x | y &lt;&lt; 10 | z &lt;&lt; 20</c>）+ 该格材质承压强度的累加和（N·s）。
	///
	/// <para>为什么按形状对而不是 thread_local：OnContactAdded 与产生接触的 CollideShape
	/// 在 Jolt 的 job 图里是不同阶段，同一 worker 线程在两者之间会处理别的 body pair，
	/// thread_local 会被覆盖。按 (shape1, shape2) 存，读侧拿两个形状指针就能查到
	/// 属于这一对的记录。</para>
	///
	/// <para>★ 生命周期：每步开始 <c>sBeginStepPairs()</c> 清空（上层在物理步进前调用）。
	/// 持续接触走接触缓存、窄相位不重跑 ⇒ 该步这对没有记录（读侧拿到 0 ⇒ 不判破坏）。</para>
	///
	/// <para>★ inVoxelShape / inOtherShape：两个形状指针（顺序无关，内部按
	/// (shape1, shape2) / (shape2, shape1) 双向匹配）。outStrength = 体素那一侧的
	/// Σ承压；outCells 拷贝体素那一侧的格号（最多 inCapacity 个，超容量截断）。
	/// 返回格号条数（0 = 这一对这步没有记录）。</para>
	static void				sBeginStepPairs();

	/// ★★★ 提前判破的步首注入：inBodies 是「每个 VoxelShape 叶子一条」的 body 运动学快照，
	/// 由 joltc 在 PhysicsSystem::Update 之前从 BodyManager 收集。建一次开放寻址索引 ⇒
	/// 窄相位里按叶子指针 O(1) 查；调用后本步的提前判破才启用。
	/// inForceRebuildHash：快照刚全量重建过时置 true —— 摊平表内存地址可能复用，
	///   但里面的叶子指针已换，必须重建开放寻址表，否则按叶子查 body 全部落空。
	static void				sSetStepBodies(const VoxelStepBody *inBodies, uint inCount,
	                                       const VoxelStepBreakConfig &inConfig,
	                                       bool inForceRebuildHash = false);
	/// ★ 步首零变更路径：本步 body 快照与上一步逐位相同（joltc 检测过）⇒ 表原样沿用，
	///   只刷判破 config + 清破环记录（不动摊平表 / 不碰哈希表 / 零拷贝）。
	static void				sSetStepBreakCfgOnly(const VoxelStepBreakConfig &inConfig);
	/// 清掉快照并禁用提前判破（旧 dll 的 BeginStep / 单测走这里，行为与旧版逐字一致）。
	static void				sClearStepBodies();
	/// 步后读回本步的破记录（C# Flush 开头调，把破帧补成 PairEvent）。返回条数。
	static uint				sGetStepBreakRecords(VoxelStepBreakRecord *outRecords, uint inCapacity);

	/// Read after stepping, before the next step starts. First query the pair and cell counts,
	/// then supply four meta slots and two strength slots per pair plus the cell/leaf buffers.
	/// The per-pair limit has already been applied when recording the break.
	static bool				sGetStepBreakBatch(uint32_t *outSizes, uint32_t *outMeta, float *outStrength,
	                                           uint32_t *outCellsA, uint16_t *outLeafA, uint32_t inCapA,
	                                           uint32_t *outCellsB, uint16_t *outLeafB, uint32_t inCapB,
	                                           uint32_t inPerPairCap);

	/// ★★★ 窄相位两段式（body 对级统一判破，2026-11-09）：窄相位的「记账趟 / 几何趟」模式开关。
	///   0 = 正常趟（记账 + 接触几何一趟跑完）；1 = 记账趟（只做 4³ 记账，不产接触几何）；
	///   2 = 几何趟（只产接触几何，记账已在记账趟做完，不重复做）。
	///   thread_local：两趟必须在**同一线程**跑完（PhysicsSystem::ProcessBodyPair 内不跨线程）。
	static void				sSetSweepMode(int inMode);
	/// 本步的提前判破是否启用（总开关 / 快照齐备）。
	static bool				sIsStepBreakEnabled();

	/// ★★★ body 对级统一判破：**所有 leaf pair 的 Σ 都累加完之后**，对整个 body 对判**一次**。
	///   判据 = 该 body 对的**全量 Σ承压**（两侧各一份）对比**该 body 对的估冲量**
	///   （各 leaf pair 的估冲量取**最大** —— 估冲量 J=(1+e)|v·axis|/(1/m1+1/m2) 是 body 级的量，
	///   逐 leaf pair 求和会把冲量放大 N 倍）。
	///   返回 true = 这一对已判破 ⇒ 接触落地前丢弃整对的流形（求解器不参与）。
	static bool				sTryBreakBodyPair(uint32 inBodyID1, uint32 inBodyID2);
	/// ★ 判破同一步把该 body 对的格号（+两侧 Σ承压）抄进破记录（定义在 sStepPairClaim 之后）。
	///   判破那一刻这次窄相位已经跑完、这一对的 leaf pair 记录全部写完 ⇒ 读到的是完整值。
	static void				sFillBreakRecordCells(VoxelStepBreakRecord &ioRecord);
	/// ★ 单趟窄相位：判破结论从 body 对回调传给接触落地点的线程内通道。
	///   写 = 窄相位跑完后写结论；读 = PhysicsSystem 落地接触前消费（破则不落地）。
	static void				sSetStepBreakVerdict(bool inBroken);
	static bool				sConsumeStepBreakVerdict();

	static uint				sGetStepPairData(const void *inVoxelShape, const void *inOtherShape,
	                                         float *outStrength, uint32_t *outCells, uint inCapacity);

	/// <summary>
	/// 聚合版读侧：inWallRoot / inPunchRoot 可以是 VoxelShape 本身，也可以是**分块体**
	/// （compound 挂多个 VoxelShape 叶子）。窄相位按叶子派发 ⇒ 记录挂在叶指针对上，
	/// 用根指针精确匹配会读到 0（症状：分块的球撞不坏墙）。这里把两侧根下所有
	/// VoxelShape 叶子收集起来，对表里所有 (墙叶 × 撞击叶) 组合的记录**按墙侧求和**
	/// Σ承压并拼接格号。每格恰好属于一个 chunk ⇒ 跨叶子不会重复计。
	/// </summary>
	/// ★ outLeafIdx / outLeafIdx2 是 **uint16_t**（叶子在根形状收集序列里的下标）。
	///   曾经是 uint8_t：256³ 地形区块按 16³ 切 = 4096 个子形状，下标被截断成 i & 255
	///   ⇒ 上层 CShapeRanges 映射到完全不相干的子块 ⇒ 破洞/碎片出现在几米外，
	///   而恰好落在前 256 个子块里的接触又是对的（"有时正常有时偏"）。
	static uint				sGetStepPairDataAggregated(const void *inWallRoot, const void *inPunchRoot,
	                                                   float *outStrength, uint32_t *outCells, uint inCapacity, uint16_t *outLeafIdx,
	                                                   float *outStrength2, uint32_t *outCells2, uint inCapacity2, uint16_t *outLeafIdx2,
	                                                   uint *outCount2,
	                                                   uint32 inWallBodyID = 0, uint32 inPunchBodyID = 0);

	/// Temporary diagnostics: ledger size, total recorded cells, snapshot mask,
	/// number of claims that could not find both leaves in the snapshot.
	static void		sDebugGetStepPairState(uint32 *outRecords, uint32 *outTotalCells,
	                                       uint32 *outLookupFails, uint32 *outMask);

	// 见 Shape::GetMaterial
	virtual const PhysicsMaterial *	GetMaterial(const SubShapeID &inSubShapeID) const override;

	// 见 Shape::GetSurfaceNormal
	virtual Vec3			GetSurfaceNormal(const SubShapeID &inSubShapeID, Vec3Arg inLocalSurfacePosition) const override;

	// 见 Shape::GetSubmergedVolume
	virtual void			GetSubmergedVolume(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const Plane &inSurface, float &outTotalVolume, float &outSubmergedVolume, Vec3 &outCenterOfBuoyancy JPH_IF_DEBUG_RENDERER(, RVec3Arg inBaseOffset)) const override;

#ifdef JPH_DEBUG_RENDERER
	// 见 Shape::Draw
	virtual void			Draw(DebugRenderer *inRenderer, RMat44Arg inCenterOfMassTransform, Vec3Arg inScale, ColorArg inColor, bool inUseMaterialColors, bool inDrawWireframe) const override;
#endif // JPH_DEBUG_RENDERER

	// 见 Shape::CastRay
	virtual bool			CastRay(const RayCast &inRay, const SubShapeIDCreator &inSubShapeIDCreator, RayCastResult &ioHit) const override;
	virtual void			CastRay(const RayCast &inRay, const RayCastSettings &inRayCastSettings, const SubShapeIDCreator &inSubShapeIDCreator, CastRayCollector &ioCollector, const ShapeFilter &inShapeFilter = { }) const override;

	// 见 Shape::CollidePoint
	virtual void			CollidePoint(Vec3Arg inPoint, const SubShapeIDCreator &inSubShapeIDCreator, CollidePointCollector &ioCollector, const ShapeFilter &inShapeFilter = { }) const override;

	// 见 Shape::CollideSoftBodyVertices
	virtual void			CollideSoftBodyVertices(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const CollideSoftBodyVertexIterator &inVertices, uint inNumVertices, int inCollidingShapeIndex) const override;

	// 见 Shape::GetTrianglesStart
	//
	// 体素形状没有"派生几何"这一层（没有三角形列表可迭代）：窄相位是直接按格子做的。
	// 需要可视化请看 JPH_DEBUG_RENDERER 下的 Draw()（它只画暴露出来的面）。
	virtual void			GetTrianglesStart(GetTrianglesContext &ioContext, const AABox &inBox, Vec3Arg inPositionCOM, QuatArg inRotation, Vec3Arg inScale) const override;

	// 见 Shape::GetTrianglesNext
	virtual int				GetTrianglesNext(GetTrianglesContext &ioContext, int inMaxTrianglesRequested, Float3 *outTriangleVertices, const PhysicsMaterial **outMaterials = nullptr) const override;

	// 见 Shape::GetStats
	virtual Stats			GetStats() const override
	{
		// 体素数组是调用方的，不算在形状自己的内存里
		return Stats(sizeof(*this), 0);
	}

	// 见 Shape::GetVolume
	virtual float			GetVolume() const override
	{
		EnsureDerived();
		return float(mNumSolidVoxels) * Cubed(mVoxelSize);
	}

	// 把形状函数注册进碰撞分发表
	static void				sRegister();

	/// 调试几何的四边形数量上限（防止网格很大时一次分配太多内存）
	static constexpr uint	cMaxDebugQuads = 65536;

	/// 体素 vs 体素：内部格（6 个邻居全是实心格、埋在自己实体里的格）的过滤档位。
	///
	/// 0 = 不过滤：内部格 x 实心的格对照常产出接触（旧默认）。
	/// 1 = **两侧**都是内部格才跳过（旧的 sSkipInteriorPairs = true 语义）。
	/// 2 = **任一侧**是内部格就跳过 —— 只有表面层 x 表面层的格对才参与接触计算。
	///     当前默认（球 × 地形这类"大实心体贴面"场景，内部格占绝大多数，全跳后
	///     "参与碰撞"的格数才与直觉的接触区域一致）。
	///
	/// ★ 风险已知：内部格 x 表面格的配对在**深嵌交错**时也承担推力（埋没接触把整块顶出来），
	///   档位 2 把它们全杀掉理论上可能让深嵌方块穿落/下陷 —— 单测（掉落 / 半格错位堆叠 /
	///   深嵌卡死）跑过再信。
	static int				sInteriorSkipPairs;

	/// 一次碰撞调用的**接触点**上限（默认 1024，运行时可调）。
	/// ★ 只限接触点：撞击记账路径（inRecord != nullptr）会扫完整个重叠区（见 keep_scanning），
	///   因为破坏判定要的是"这一击撞到的完整格集合"。非记账路径行为不变（到顶即停）。
	/// ★ 去重哈希表容量随它自动放大（4 倍），不再有 4096 的硬上限。
	static int				sMaxContactPoints;

	/// 每对每侧的**格号记录**上限（默认 8192，运行时可调 64~1048576）。
	/// 高速深嵌时单侧相交格可达数万 —— 4096 定长会把洞形截断，表现为"撞穿但只挖掉一部分"。
	/// 记录缓冲是 std::vector、按需增长（clear 保容量）⇒ 只在真的需要时才占内存。
	static int				sMaxCellsPerSide;

	/// ★ 记账聚合开关（**默认 true = 4³ 块级记账**，线上就用这一档；false = 旧逐格记账，只给单测 A/B）。
	/// true ⇒ 记账走 `carve_separate` 独立 4³ 通路（一次 GetWord 判整块、每块写 1 条带 bit31 的块号），
	/// 与接触几何零耦合（接触恒逐格，见 2026-12-14 删除块抽样）。
	static bool				sRecordBlockAgg;
	static int				sRecordBlockShift;		// 2 = 4×4×4 = 64 格 / 3 = 8×8×8 = 512 格

	/// 体素 vs 体素：强制指定"遍历侧"（0 = 自动选格数少的一侧，1 = 强制遍历 shape1，2 = 强制 shape2）。
	/// 仅供单元测试做"两个方向结果一致"的对照，运行时不要设置。
	static int				sIterateSideOverride;

	/// 体素 vs 体素：旋转网格的"薄板列枚举"快路径（A/B 用，默认 1 = 开）。语义（接触集合）不变，
	/// 只改遍历侧的枚举方式与访问顺序，见 VoxelShape.cpp 里 sCollideVoxelGrids 的 2b / 4c-pre 说明。
	///
	/// 背景：meet 盒是**世界空间**的轴对齐盒，某一侧带旋转时它映回该侧局部空间会被撑成"肥 AABB"
	/// —— 世界里几格厚的接触薄板，局部空间变成几十层厚的大盒。球落地后翻滚就是这个形态：
	/// 按肥盒整遍要访问几万格（实测 80^3 球贴地 5.2 ms/query，轴对齐同姿态 0.3 us），
	/// chunk 剪枝在这种"松到没边"的区间上剪不动。快路径改按"列"枚举：对垂直于最贴合世界 Y 的
	/// 局部轴的每一列，三条世界轴约束各解一个一维仿射区间求交，只访问格心落在 meet 盒内的格子。
	/// 遍历侧改选带旋转的一侧；两侧都旋转或都是小物体时走原路径。
	static int				sRotatedFastPath;

	/// 窄相位统计（进程级累计，编辑器调试面板读取后清零）：
	/// sStatVisitedCells = 本步以来"遍历过"的体素格数（含 IsSolid 为空的格子），
	/// sStatSolidCells   = 其中"实心、真正进入接触计算"（run_cell）的格数，
	/// sStatContacts     = 实际产出的接触点数（AddHit 次数），
	/// sStatNarrowPhaseNs = 窄相位累计耗时（纳秒，sCollideVoxelVsVoxel / sCollideConvexVsVoxel 的整函数墙钟），
	/// sStatNarrowPhaseCalls = 窄相位调用次数（区分"每次查询固定开销"与"每格成本"用）。
	/// sStatProbes = 候选循环探测次数（格对数：实心遍历格 × 其候选区间内逐格 IsSolid 的次数），
	///   用来拆"每格成本 = 探测次数 × 单次探测"还是"每格固定开销主导"。
	static std::atomic<uint64>	sStatVisitedCells;
	static std::atomic<uint64>	sStatSolidCells;
	static std::atomic<uint64>	sStatContacts;
	static std::atomic<uint64>	sStatNarrowPhaseNs;
	static std::atomic<uint64>	sStatNarrowPhaseCalls;
	static std::atomic<uint64>	sStatProbes;
	static std::atomic<uint64>	sStatNarrowPhaseMaxNs;
	/// 诊断：位图扫描走到的实心格数（visit_cell 入口）。表面枚举路径（sInteriorSkipPairs == 2）
	/// 改按表面位图枚举后，这里直接就是**表面格数**（内部格在子块/行级就被 0 字跳过，不再访问）；
	/// 非表面枚举路径仍是全部实心格。
	static std::atomic<uint64>	sStatScanCells;
	/// 诊断：EnsureDerived（派生统计/摘要/表面位图惰性构建）的本帧调用次数与累计耗时。
	/// 正常稳态应为 0 次/帧；若每帧都有，说明派生缓存在被反复失效或新建形状首次碰撞 —— 是"固定开销"的候选来源。
	static std::atomic<uint64>	sStatEnsureDerivedCalls;
	static std::atomic<uint64>	sStatEnsureDerivedNs;
	static void					TakeEnsureDerivedStats(uint64 &outCalls, uint64 &outNs);
	/// 诊断：列枚举路径（use_columns，visit_column）访问过的格数——用来判断一对查询走的
	/// 到底是"位图扫描"（sVisitSolidVoxelsInBox，scan++）还是"列枚举"（column++）。
	static std::atomic<uint64>	sStatColumnCells;
	/// 逐格热点诊断开关（默认开）。逐格统计（scan/visited/solid/probes/contacts/column 的
	/// fetch_add）与探测段计时（每格两次 steady_clock::now()）都是**纯诊断开销**——机器满载时
	/// 时钟读取与原子操作放大数倍，会污染"每格成本"测量。关掉后这些计数读 0，但调用级计时
	/// （sStatNarrowPhaseNs / MaxNs / walk）照常，用于 A/B 测"诊断本身值多少 ns/格"。
	static std::atomic<bool>	sHotStatsEnabled;
	static void					SetHotStatsEnabled(bool inEnabled) { sHotStatsEnabled.store(inEnabled, std::memory_order_relaxed); }
	static bool					GetHotStatsEnabled() { return sHotStatsEnabled.load(std::memory_order_relaxed); }
	/// 诊断：最近一次 voxel-vs-voxel 的遍历侧（0/1）与该侧的 range（格空间盒）。
	static std::atomic<int>		sStatLastIterSide;
	static int					sStatLastRange[6];
	/// 单次最大调用的快照（那次调用的 遍历/实心/探测 计数；mutex 保护，诊断用）
	static std::mutex			sNarrowPhaseMaxMutex;
	static uint64				sNarrowPhaseMaxVisited;
	static uint64				sNarrowPhaseMaxSolid;
	static uint64				sNarrowPhaseMaxProbes;
	static uint64				sNarrowPhaseMaxProbeNs;
	static uint64				sNarrowPhaseMaxWalkNs;
	static uint64				sNarrowPhaseMaxSubTests;
	static uint64				sNarrowPhaseMaxSubEmpty;
	static uint64				sNarrowPhaseMaxScan;
	static int					sNarrowPhaseMaxRange[6];

	/// 调试查询盒的全局序号计数器（见 RecordDebugQueryBox）。
	static std::atomic<uint32>	sDebugQueryStamp;

	/// 读取并清零统计计数（多线程下取的是"读取瞬间"的快照，误差一个并发增量以内）。
	static void				TakeQueryStats(uint64 &outVisited, uint64 &outSolid, uint64 &outContacts, uint64 &outNarrowPhaseNs, uint64 &outNarrowPhaseCalls, uint64 &outProbes, uint64 &outNarrowPhaseMaxNs, uint64 &outMaxCallVisited, uint64 &outMaxCallSolid, uint64 &outMaxCallProbes, uint64 &outMaxCallProbeNs);

	/// 读取并清零扫描诊断（读取即清零；side/range 是"最后一次查询"的快照，不清零）：
	/// outScanCells = sStatScanCells（visit_cell 入口计数，含被表面过滤跳掉的内部格），
	/// outIterSide = 最近一次 voxel-vs-voxel 的遍历侧（0/1，-1 = 尚无），
	/// outRange = 该遍历侧的 range（格空间盒，min x/y/z + max x/y/z；无 range 时全 -1）。
	static void				TakeScanStats(uint64 &outScanCells, uint64 &outColumnCells, int &outIterSide, int outRange[6]);

	/// 读取并清零"单次最大调用"快照的扫描部分（与 TakeQueryStats 清零的字段互不重叠，
	/// 但面板须**先**调本函数再调 TakeQueryStats——两者各自 clear 自己的字段）：
	/// outScan = 该次调用的 sStatScanCells 差值（枚举器扫过的格，含被表面过滤跳掉的），
	/// outRange = 该次调用的遍历侧 range（thread_local 归属，并发调用也归到自己的调用）。
	static void				TakeMaxCallScanStats(uint64 &outScan, uint64 &outWalkNs, uint64 &outSubTests, uint64 &outSubEmpty, int outRange[6]);

	/// 实心格包围范围（格下标，闭区间；EnsureDerived 保证统计有效）。无实心格时 min > max。
	void					GetSolidRange(int outMin[3], int outMax[3]) const;

	/// 临时诊断（VoxelShapeSurfaceDebug 用，验证后删除）
	int						DebugCountSurfaceInRange(const int *inRange) const { return CountSurfaceCellsInRange(inRange); }
	int						DebugVisitSurfaceBox(const AABox &inBox) const;

	/// 调试用：记录最近一次窄相位查询用来筛选体素的局部包围盒（形状局部空间），供编辑器
	/// 调试面板（VxlJoltDebugWindow）画"查询框"。非原子写入 —— 只在调试时看个大概，并发下
	/// 最多看到一次撕裂值，不影响物理。
	void					RecordDebugQueryBox(const AABox &inBox) const
	{
		mDebugQueryBox = inBox;
		mDebugQueryStamp = sDebugQueryStamp.fetch_add(1, std::memory_order_relaxed) + 1;
	}

	/// 调试用：取最近记录的查询盒 + 记录时的全局序号。
	void					GetDebugQueryBox(AABox &outBox, uint32 &outStamp) const
	{
		outBox = mDebugQueryBox;
		outStamp = mDebugQueryStamp;
	}

	/// 调试用：查询盒记录的全局序号计数器（每次 RecordDebugQueryBox 递增）。
	static uint32			sGetDebugQueryStamp() { return sDebugQueryStamp.load(std::memory_order_relaxed); }

	/// 体素 vs 体素：接触法线（= 深度方向、接触点推出方向）取自哪里。0~2 = 见下；
	/// 每条的实测性能与更细的取舍见 VoxelShape.cpp 里 sNormalMode 定义处的说明。
	///
	/// 0 = **两个网格整体 OBB 的 SAT 轴**。所有格对共用同一根轴 ⇒ 接触方向一致，
	///     深嵌交错时不会互相抵消，行为等于"实心大盒撞实心大盒"。
	///     代价：包围盒表达不了局部表面 —— 环面落圆锥这类**曲面/斜面**接触会给出与接触面
	///     无关的方向（甜甜圈会被圆锥顶着往上弹、球放环心会自旋）。
	/// 1 = **逐对格心连线**（纯球语义，内切球）。direction = normalize(格心2 - 格心1)，法线跟随局部几何；
	///     深度 = 内切球半径和 - |Δc|（与球筛 dist_limit_sq 同半径 ⇒ 球筛通过 ⇔ depth >= 0 自洽）；
	///     接触点在两侧内切球面上（半格长）。★ 半径不能用 OBB 支撑半径（L1 八面体）：斜连线上
	///     虚高，错位 dx 的正对格对真实重叠 = 0 却算出 0.09~0.22 格假穿透 + 0.1~0.6 斜法线 ⇒
	///     轴对齐方块被成片斜推 ⇒ 平地极限环抖动（Python 对拍 + VoxelShapeDropJitterDiag 实证：
	///     tilt0 峰峰 0.57 格 -> 0.05 格）。轻微穿透是球语义常态，交给 Jolt slop 吸收。
	///     ★ **八格全实心例外**：候选格的 2x2x2 邻域八格全实心（= 整格埋住）时改用
	///     整网格全局轴：埋住时没有"表面朝哪"可言、两侧格心已重叠到一起（连线
	///     方向对数值误差极敏感），而逐对方向互相抵消会把方块**卡在地形里**（实测
	///     埋 3 格：改前只顶出 0.03 m 就停住、仍埋着 2.6 格，改后顶到地表）。
	/// 2 = **局部 2x2x2 邻域分类**（**默认**）。把遍历侧那一格（b）映射到候选侧格空间 ——
	///     在那里 b 是轴对齐的 AABB（半宽 = 0.5 * (|step0| + |step1| + |step2|)）—— 用它圈出候选侧
	///     的 2x2x2 邻域（8 格，每轴跨 1~2 格，只跨 1 格时按格心偏向补一格），数这 8 格里**候选侧**
	///     的实心格，按排布定法线（全部在格空间里算，不需要投影）：
	///       1 格 -> 球语义（b 格心离开该格心）；2 格同轴 -> 胶囊（离开线段最近点）；
	///       4 格同面 -> 面法线（指向空格那一侧）；7 格 -> 推向唯一的空格；
	///       6 格（两块空格）-> 把两空格连成线段、推向最近点；8 格 -> 完全埋住，用整网格全局轴；
	///       其余（3 / 5 格、对角 2 格、两条平行棱…）-> 贪心拆成"面 > 棱 > 单格"的基本块，
	///       每块算一个方向、按块内格数加权合并成一条。
	///     ★ 动机：整网格 SAT 的 half 由 size 决定、**不含空气**，大网格里"90% 是空气"时全局轴退化
	///     成"离哪个盒面最近"，与真实接触面无关（8 m 地形块 vs 0.5 m 碎块 ⇒ 碎块贴边时法线变纯水平、
	///     左右横跳）。2x2x2 只看得见眼前的 8 格 ⇒ 方向由真实重叠轮廓决定。
	///     ★ 仍遵守"两网格整体 SAT 先定一根轴"的契约：只有"完全埋住（8 格）"才用它。
	///     ★ 性能（`VoxelShapeNormalModePerformance`，Release，us/query，min-of-5x200x3）：
	///     地形 x 碎块 64 对：平地表 15.90 -> 16.32（+2.6%）、坑壁 15.86 -> 17.25（+8.8%）；
	///     体素 x 体素：1024 对深重叠 31.37 -> 43.69（+39%）、64 对浅接触 3.41 -> 5.49（+61%，绝对 +2.1 us）。
	///     差距来源 = **每格对 8 次位图查询**（已按 4x4x4 子块做字缓存，平均 1.95 次 load）
	///     + 1~5 格分支的贪心拆块。C 场景探针（跳过 8 格查询）实测 28.4 us。
	/// ★ 无论取哪个，**格对的集合完全不变**（跨格枚举 + 球心距筛选与法线无关）⇒ 0/1/2 是同一次
	///   遍历下的严格对照，接触数差异只来自深度筛选。
	static int				sNormalMode;

	/// mode 2 的 2x2x2 块掩码缓存（A/B 用，默认 1 = 开）。语义完全相同，只影响性能。
	///
	/// 背景：mode 2 的块起点 lo4[k] = a[k] 或 a[k]-1（a = 候选侧这一格），而枚举窗口的起点是
	/// floor(c-0.5)（c = 遍历格心在候选格空间的坐标）—— 两者对真实重叠的格对**逐位相同**，也就是
	/// "同一个遍历格的所有候选用的是同一个块"。所以在一个遍历格内记下上一次的 lo4，命中就跳过
	/// build_block_mask 的 8 次位查询（字缓存后约 2 次 load）。
	/// 命中率取决于"每个遍历格有几个候选"：1 个候选 ⇒ 0%，2 个 ⇒ 50%。
	static int				sBlockMaskCache;



	/// 诊断用：上一次 sCollideVoxelGrids 里整网格 SAT 的 [0] = 最小重叠（选中的轴）、
	/// [1] = 次小重叠。比值 best/second 是"扁平（面/斜面）接触"还是"三轴深嵌"的候选判据。
	/// 只在 sNormalMode != 0 之外的诊断场景读；正常运行时不要依赖。
	/// ★ 窄相位是多线程的 ⇒ 这里必须是原子的：普通 float 数组被多个 worker 同时写是数据竞争
	///   （同一个对象被并发写），TSAN/并发分析会直接报出来。
	static atomic<float>	sLastGridOverlap[2];

	/// sFixAxisSign 的统计（诊断用）：[0]=调用 [1]=未干预 [2]=定了符号 [3]=其中真翻转
	static atomic<uint32_t>	sAxisFixStats[4];

	/// 诊断用：按“分支 × 法线朝上/朝下”计数
	///   [0]/[1] = 全局轴分支（n4==8 整格埋住），up/down
	///   [2]/[3] = 纯整面（n4==4 快速路径）
	///   [4]/[5] = 加权混合
	///   [6] = n4==8 的格对数，[7] = n4==0 的格对数
	///   [8] = 所有接触 |normal.y| 的累加（×1000 取整），[9] = |normal.y| < 0.5 的条数（近水平法线）
	static atomic<uint64>	sDiagBranch[10];
	/// 上面计数的总开关（默认关：开着会在热路上每接触一次原子加）
	static bool				sDiagBranchEnabled;

private:
	// ---- 分块几何常数：8x8x8 的 chunk 和 4x4x4 的子块 ----
	//
	// 占用位图里**一个 uint64 就是一个 4x4x4 子块**（64 格填满 64 bit），所以 4x4x4 同时是
	// "存储的原子单位"和"跳过的原子单位"：
	//   跳过一层：一个 4x4x4 子块为空 -> 一次 64 位比较，跳过 64 格；
	//   跳过一层：字里的一个 nibble（一行 4 格）为空 -> 一次移位 + 掩码，跳过 4 格。
	// ★ 早先那版这里还有第二份索引 mChunkMasks（每个 chunk 8 个连续 uint64 的占用掩码），
	//   它**已删除** —— 那份掩码是对体素数据的派生副本，就地编辑后可能过期（往掩码为 0 的 chunk 里
	//   加一格会被整块跳过 ⇒ 漏碰撞）。现在两级跳过直接读占用位图本身，不存在过期问题。
	// ★ 8x8x8 这个粒度**不占物理侧任何存储**，也**不参与物理**：一个 chunk = 2x2x2 个 texel，它只是
	//   渲染侧材质图的粒度（每个 chunk 一个方块编号）。物理材质是整形状一个（见 GetMaterial），
	//   逐格/逐 chunk 的方块类型从来不参与摩擦/弹性。
	static constexpr int	cChunkShift = 3;										///< 每个 chunk 每个轴 8 格
	static constexpr int	cChunkSize = 1 << cChunkShift;							///< 8
	static constexpr int	cChunkMask = cChunkSize - 1;							///< 7
	static constexpr uint	cChunkVolume = cChunkSize * cChunkSize * cChunkSize;	///< 512
	static constexpr int	cSubChunkShift = 2;										///< 子块每个轴 4 格
	static constexpr int	cSubChunkSize = 1 << cSubChunkShift;					///< 4
	static constexpr int	cSubChunkMask = cSubChunkSize - 1;						///< 3
	static constexpr int	cNumSubChunksPerAxis = cChunkSize / cSubChunkSize;		///< 每轴 2 个子块
	static constexpr uint	cSubChunkVolume = cSubChunkSize * cSubChunkSize * cSubChunkSize;	///< 64 = 一个 uint64 的位数
	static constexpr int	cChunkWords = cChunkVolume / 64;						///< 一个 chunk 8 个字（512 bit = 2x2x2 个 texel）

	/// 占用位图沿一个轴的 texel 数 = ceil(格数 / 4)（至少 1，免得退化尺寸下算出 0）
	static inline int		sGetTexelCount(int inSize)
	{
		return JPH::max(1, (inSize + cSubChunkMask) >> cSubChunkShift);
	}

	/// 子块在 chunk 里的序号（0..7）
	static inline uint		sGetSubChunkIndex(int inX, int inY, int inZ)
	{
		return uint(((inX >> cSubChunkShift) & (cNumSubChunksPerAxis - 1))
			| (((inY >> cSubChunkShift) & (cNumSubChunksPerAxis - 1)) << 1)
			| (((inZ >> cSubChunkShift) & (cNumSubChunksPerAxis - 1)) << 2));
	}

	/// 格在所属子块的那个 uint64 里的位序号（0..63）：lx + ly * 4 + lz * 16
	/// ★ x 占最低 2 位 ⇒ 一行连续 4 个 x 正好是一个 nibble，可以一次判空整行（见 sVisitSolidVoxelRunsInBox）。
	static inline uint		sGetSubChunkBit(int inX, int inY, int inZ)
	{
		return uint((inX & cSubChunkMask) | ((inY & cSubChunkMask) << cSubChunkShift) | ((inZ & cSubChunkMask) << (2 * cSubChunkShift)));
	}

	/// 返回编码 inSize 个格子位置所需要的最小二进制位数（例如 10 个格子需要 4 位）
	static uint				sGetBitsForSize(int inSize);

	/// 三轴格数（按下标取）
	inline int				GetAxisSize(int inAxis) const			{ return inAxis == 0? mSizeX : inAxis == 1? mSizeY : mSizeZ; }

	/// 惰性统计：实心格数 / 实心包围范围 / 质量属性。只在真正需要时扫一遍（按占用位图的 4x4x4 字扫），
	/// 之后一直复用，直到 Recalculate() 让它失效或就地改体素做增量维护。
	/// ★ 静态地形区块不会调用 GetMassProperties / GetNumSolidVoxels，所以整块**一次都不扫**。
	void					EnsureDerived() const;

	/// UpdateSolid() / UpdateSolids() 的公共实现：就地改一格并增量维护缓存，**不含**数据版本切换。
	/// 返回 true 表示这一格的**实心性**发生了变化（调用方据此决定是否需要换数据版本）。
	/// 越界坐标会被忽略并返回 false；写入值与当前值相同时不做任何缓存更新。
	bool					sApplyVoxelEdit(int inX, int inY, int inZ, bool inSolid) const;

	/// 手写的"体素网格 vs 体素网格"窄相位。
	///
	/// 这是 VoxelShape 性能和行为的关键路径，刻意**不走**碰撞分发表：
	/// 1. 先对两个网格的整体 OBB 做一次 SAT，求出唯一的最小分离轴（世界空间）—— 所有接触点共用这一根轴。
	///    ★ 这一步不能省：如果让每个格子各自算最小分离轴，深穿透（两个立方体大面积重合）时三轴会打平，
	///      每格挑到的轴都不一样，法线互相矛盾，求解器收到的净推进力抵消 ⇒ 表现为"两个方块叠在一起
	///      互相插着、推不开"。
/// 2. 再遍历两个网格重叠区里的实心格对（用分块掩码跳过空块）。**遍历侧**取重叠区格数少的那一侧
///    （大网格 vs 小方块时省一半以上的遍历）。格对用**跨格枚举**筛选：把遍历侧的格心映射到候选侧
///    的格坐标系，每轴取 floor(c-0.5-e) .. ceil(c+0.5+e)-1（e = 全局轴方向上的推测余量，对齐时
///    水平方向 e = 0），再在格下标空间做一次球心距回收（跨格集合是盒子重叠集，比内切球宽）。
///    每个候选产出 1 个点接触：法线/深度沿全局轴（与实心大盒同一根轴、同一个公式），接触点 =
///    格心沿轴推到各自的格面；不填 mShape1Face/mShape2Face（面为空时 Jolt 退回单点接触）。
///    遍历顺序**由外往中心**：接触数被 cMaxVoxelContacts 截断时保留的仍是整片外围，不会只剩单边。
///    ★ 但**记录相交体素不受这个上限约束**：到 1024 个接触点后只是不再产接触点，
///      逐格枚举继续扫完（见 inRecord，撞击破坏要的是"这一击撞到的全部格子"）。
	static void				sCollideVoxelGrids(const VoxelShape *inVoxel1, Vec3Arg inScale1, Mat44Arg inCenterOfMassTransform1, const SubShapeIDCreator &inSubShapeIDCreator1,
											   const VoxelShape *inVoxel2, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator2,
											   const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector,
											   StepPairRecord *inRecord);

	/// 所有实心体素共享的单位盒子：边长 1、中心在原点、**凸半径 0**。
	/// 凸半径必须是 0，否则每格都会被撑大 cDefaultConvexRadius（默认 0.05 m），体素之间会互相"膨出"。
	static const BoxShape *	sGetUnitBox();

	/// 游程合并用的拉伸盒池：长度 2..cMaxRunLength 各一个，半尺寸 (0.5, L/2, 0.5)（单位 = 格），
	/// 乘上格缩放后正好覆盖 L 个连续的格子（格边长 1、中心在格心）。凸半径 0（同 sGetUnitBox）。
	/// 局部 Y 轴 = 游程方向（由调用方旋转到 run_axis）。一次建成、只读访问 —— 窄相位是多线程的，
	/// 所以这里不能有惰性写入。
	/// 游程合并的收益来源：形状分发 / mesh 树遍历 / 结果构造这些**每次调用**的固定开销，逐格付一遍
	/// 变成每 L 格付一遍。
	static const BoxShape *	sGetUnitStretchedBox(int inRunLength);

	/// 一根拉伸盒最多覆盖多少格。更长的游程会拆成多段（尾段可能只剩 1 格，那时用单位盒）。
	static constexpr int	cMaxRunLength = 64;

	/// 遍历 inLocalBox 覆盖到的所有**实心**体素，对每格调用一趟 inVisitor：
	///
	///		inVisitor(x, y, z, inCellTransform, inCellScale)
	///
	/// - inLocalBox：体素形状的**未缩放局部空间**（也就是 GetVoxelCenter 返回坐标的那个空间，单位：米）里的
	///   轴对齐盒。窄相位用它把遍历范围限制在"两个形状包围盒的重叠区"里。
	/// - inVoxelScale / inVoxelTransform：施加在体素形状上的缩放与质心变换，用来算格子的目标空间变换。
	/// - inCellTransform：该格共享的"单位盒子"（边长 1、中心在原点）到目标空间的**旋转 + 平移**部分
	///   （平移量就是格心）。注意这里**不含**边长缩放，否则每格都要多存一个矩阵。
	/// - inCellScale：施加在该格单位盒子上的缩放，等于 inVoxelScale * mVoxelSize。
	///   ★ 单位盒子乘上它才等于真正的体素格子大小 —— 所以取格子的面/顶点时**必须**把这个缩放带上，
	///     只用 inCellTransform 会得到一个边长 1 米的盒子（接触面变大、接触点散到网格外面去）。
	///
	/// 这套"把格子的变换算好再交给访问者"的设计，是为了让所有窄相位回调都只关心"拿到这一格怎么用"，
	/// 不必各自重复一遍格心/缩放/SubShapeID 的换算。
	///
	/// 遍历按 8x8x8 的 chunk 推进，块内再按 4x4x4 的子块跳过空子块（每格所属的那个 64 位字直接
	/// 从占用位图里取，见 GetWord），所以在一张大而稀疏的网格上，开销只取决于
	/// "重叠区里真正有实心格的那几个子块"。
	///
	/// tOutsideIn = true 时从重叠区**由外往中心**遍历（每轴取 下界, 上界, 下界+1, 上界-1, ...），
	/// 而不是的下标顺序遍历。用途：接触数被 cMaxVoxelContacts 截断时，先被保留的是**外圈**的格子
	/// —— 截断后剩下的接触仍然分布在整片重叠区的外围（形心与整片重合），不会像顺序截断那样只剩
	/// 一侧的接触（那会让物体被支撑在单边、发生倾斜/下陷）。默认 false = 保持上游顺序。
	template <bool tOutsideIn = false, bool tSurfaceOnly = false, class F>
	void					sVisitSolidVoxelsInBox(const AABox &inLocalBox, Vec3Arg inVoxelScale, Mat44Arg inVoxelTransform, const F &inVisitor) const;

	/// 与 sVisitSolidVoxelsInBox 同一个遍历范围，但把**沿局部 X 轴连续、且体素值相同**的实心格合并成
	/// "游程"，每个游程只调用一次 inVisitor：
	///
	///		inVisitor(inX, inRunLength, inY, inZ, inFirstCellTransform, inRunCenter, inRunAxis)
	///
	/// - inX / inY / inZ：游程**第一格**的下标（也是 SubShapeID 编码用的坐标）。游程内体素值相同，
	///   所以用首格的 SubShapeID 取材质/法线都是对的。
	/// - inRunLength：游程长度（≥ 1）。超过 cMaxRunLength 的游程会被拆成多段。
	/// - inFirstCellTransform：第一格的变换（单位盒 -> 目标空间的旋转 + 平移）。只有 inRunLength == 1
	///   （退化回单格内切球）时会用到；多格时用 inRunCenter / inRunAxis 构造胶囊。
	/// - inRunCenter：游程中心的目标空间坐标（= 首尾格心的中点，也是胶囊中心）
	/// - inRunAxis：目标空间里"x 下标 +1"的方向（单位向量；胶囊局部 Y 轴对齐到它）。整个查询里是常量。
	///
	/// 为什么沿 X：占用位图里 x 占**最低**的 2 位（一行连续 4 个 x 正好是一个 nibble），所以扫一行
	/// 只需要"每个 4 格组取一个字 + 移位"，比逐格判实心省掉 3/4 的访存。
	/// ★ 游程是"连续实心格"的最大段（**不再按体素值断段** —— 材质已经移到按 chunk 的材质图上，
	///   体素里没有逐格的值了）。
	template <class F>
	void					sVisitSolidVoxelRunsInBox(const AABox &inLocalBox, Vec3Arg inVoxelScale, Mat44Arg inVoxelTransform, const F &inVisitor) const;

	/// 求体素未缩放局部空间里的一个轴对齐盒所覆盖的格子下标区间（闭区间，已经 clamp 进网格，并且和实心格范围求交）。
	/// 返回 false 表示没有交集，可以整个跳过。
	/// 实心格集合的世界 AABB（8 角点经质心变换 x 形状缩放，与 sWorldBoxToVoxelLocal 互逆）。
	/// 窄相位用它把遍历范围裁到「双方实心格可能重叠的区域」；派生统计无效时回退整网格（保守）。
	static AABox				sSolidAABBWorld(const VoxelShape *inVoxel, Mat44Arg inCenterOfMassTransform, Vec3Arg inScale);

	/// range（闭区间格下标）覆盖范围内的实心格总数：按 8^3 chunk 摘要累加，x/z 按 chunk、y 按 1 格分层
	/// （球贴地的场景里 y 是唯一被"切薄"的轴）。摘要无效（未 EnsureDerived）时返回 -1，调用方回退盒格数。
	int						CountSolidCellsInRange(const int *inRange) const;

	/// range 内的**表面格**总数（实心且 6 邻不全实心）。口径与回退同 CountSolidCellsInRange。
	int						CountSurfaceCellsInRange(const int *inRange) const;

	/// 全量重建表面格位图与 chunk 表面摘要（EnsureDerived 末尾调用；之后由 sApplyVoxelEdit 增量维护）。
	void					BuildSurfaceCache() const;

	/// chunk (cx,cy,cz) 是否"自身全实心且 6 个邻 chunk 也全实心"⇒ 块内所有格都是内部格（6 邻居实心），
	/// 与另一个同样全内部的块之间不会产生有意义的接触（埋没对）。摘要无效或越界时返回 false（保守）。
	bool					IsChunkAllInterior(int inCx, int inCy, int inCz) const;

	bool					sGetCellRange(const AABox &inLocalBox, int &outMinX, int &outMinY, int &outMinZ, int &outMaxX, int &outMaxY, int &outMaxZ) const;

	/// 找到 inLocalPosition 所在格子里"最靠近该点、且是暴露面（邻居为空）"的那个面，返回它的法线。
	/// 返回 false 表示这个格子六个邻居全是实心（点在实体内部深处，没有可以直接推出去的面）。
	bool					FindClosestVoxelFace(int inX, int inY, int inZ, Vec3Arg inLocalPosition, Vec3 &outNormal) const;

	/// 判断一个格子的某个面是否是暴露面（该方向的邻居为空）
	inline bool				IsVoxelFaceExposed(int inX, int inY, int inZ, int inDX, int inDY, int inDZ) const
	{
		return !IsSolid(inX + inDX, inY + inDY, inZ + inDZ);
	}

	/// 判断一个实心格是否是**内部格**：6 个邻居全是实心（埋在实体内部，没有任何暴露面）。
	/// 只在 sInteriorSkipPairs != 0 时参与体素 vs 体素的格对过滤（见该开关的说明）。
	inline bool				IsVoxelInterior(int inX, int inY, int inZ) const
	{
		return IsSolid(inX - 1, inY, inZ) && IsSolid(inX + 1, inY, inZ)
			&& IsSolid(inX, inY - 1, inZ) && IsSolid(inX, inY + 1, inZ)
			&& IsSolid(inX, inY, inZ - 1) && IsSolid(inX, inY, inZ + 1);
	}

	// ---- 窄相位分派函数（在 sRegister() 里注册进 CollisionDispatch 的分发表）----
	//
	// 体素形状不做"整体一次凸查询"，而是遍历重叠区里的每一格：
	// - 对方也是体素时 -> 走下面的手写快路径 sCollideVoxelGrids（不查表、不造形状对象）
	// - 对方是凸/网格形状时 -> 每格与共享的单位盒子一起交给常规凸通道（见 .cpp 里的详细说明）
	// 三个函数的形状参数顺序与遍历的对象不同，注释在 .cpp 里有详细说明。

	/// (任意形状, 体素) 的 collide：遍历**体素**（参数 inShape2）的实心格
	static void				sCollideConvexVsVoxel(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, const ShapeFilter &inShapeFilter);

	/// (实体轮胎形状, 体素) 的专用 collide：轮胎作为独立刚体撞体素地形/碎块走这里（脱不脱离都用）。
	/// 内圈半径 = 轮胎形状半径（定接触点），外圈半径 = 内圈 + mNormalOuterRadiusExtra（定法线合并范围）。
	/// 外圈内多个体素的「体素→轮心」方向按横向距离加权平均成**单法线**（完整三维，不去 x 分量），
	/// 合并成单接触点 AddHit 一次。
	static void				sCollideTireVsVoxel(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, const ShapeFilter &inShapeFilter);

	/// (体素, 任意形状) 的 collide：遍历**体素**（参数 inShape1）的实心格
	static void				sCollideVoxelVsVoxel(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, const ShapeFilter &inShapeFilter);

	/// (任意形状, 体素) 的 cast：遍历**体素**（参数 inShape）的实心格
	static void				sCastConvexVsVoxel(const ShapeCast &inShapeCast, const ShapeCastSettings &inShapeCastSettings, const Shape *inShape, Vec3Arg inScale, const ShapeFilter &inShapeFilter, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, CastShapeCollector &ioCollector);

#ifdef JPH_DEBUG_RENDERER
	/// 把"暴露出来的面"输出成三角形列表（在体素形状的局部空间里，已经含 voxelSize 缩放）。
	/// 只输出暴露面：内部面永远看不到；顶点按"从外面看逆时针"（CCW）排列，否则会被背面剔除掉。
	void					BuildDebugGeometry(Array<DebugRenderer::Triangle> &outTriangles) const;
#endif // JPH_DEBUG_RENDERER

	// ---- 由构造参数决定、之后不再改变的数据 ----
	int						mSizeX = 0;						///< 沿 X 轴的体素数量
	int						mSizeY = 0;						///< 沿 Y 轴的体素数量
	int						mSizeZ = 0;						///< 沿 Z 轴的体素数量
	float					mVoxelSize = 0.0f;				///< 单个体素的边长（米）
	const uint64 *			mOccupancy = nullptr;			///< 占用位图，1 bit/体素（不拥有所有权）
	Array<uint32>			mMaterialHeader;				///< 逐体素材质：每 8³ chunk 一个 uint32（**形状自己的拷贝**，见 SetMaterialData）
	Array<uint64>			mMaterialData;					///< 逐体素材质：记录池（索引表 + 编号位流），同上
	int						mTexelsX = 1;					///< 占用位图沿 X 轴的 texel 数 = ceil(mSizeX / 4)
	int						mTexelsY = 1;					///< 占用位图沿 Y 轴的 texel 数 = ceil(mSizeY / 4)
	int						mTexelPlane = 1;				///< 一个 z 层的 texel 数 = mTexelsX * mTexelsY（省一次乘法）
	float					mDensity = 1000.0f;				///< 密度（kg/m^3）
	RefConst<PhysicsMaterial> mMaterial;					///< 碰撞材质

	// ---- Recalculate() 计算出来的缓存（因为 Recalculate() 是 const，所以这里是 mutable）----
	mutable uint			mVersion = 0;					///< 每次 Recalculate() 取一个新的全局唯一值：让按版本号缓存的东西（调试几何等）失效
	mutable uint			mNumSolidVoxels = 0;			///< 实心体素数量
	mutable int				mSolidMin[3] = { 0, 0, 0 };		///< 实心体素包围范围的最小格子下标（X, Y, Z）
	mutable int				mSolidMax[3] = { -1, -1, -1 };	///< 实心体素包围范围的最大格子下标（闭区间；没有实心格时 max < min）
	mutable Vec3			mHalfExtent = Vec3::sZero();	///< 0.5 * size * voxelSize，形状局部空间里的半长
	mutable uint			mBitsX = 0;						///< 编码 X 坐标需要的 SubShapeID 位数
	mutable uint			mBitsY = 0;						///< 编码 Y 坐标需要的 SubShapeID 位数
	mutable uint			mBitsZ = 0;						///< 编码 Z 坐标需要的 SubShapeID 位数
	mutable MassProperties	mMassProperties;				///< 质量与转动惯量（转动惯量绕形状原点，即网格中心）
	mutable Vec3			mCenterOfMass = Vec3::sZero();	///< 物理质心偏移（相对网格中心），默认 0 = 网格中心，见 SetCenterOfMass
	mutable double			mInertiaDiag[3] = { 0.0, 0.0, 0.0 };	///< 惯量对角元的累加值（用 double：增量编辑一格一格加减，float 在大量删除时会有可观的消减误差）
	mutable double			mMassCenterSum[3] = { 0.0, 0.0, 0.0 };	///< Σ 格心坐标，三个轴各一个（GetMassCenter 的分子；与惯量同一套 double + 增量维护）
	mutable bool			mDerivedValid = false;					///< 实心格数 / 包围范围 / 质量属性 / 质心累加是否已统计（惰性，见 EnsureDerived）
	mutable std::mutex		mDerivedMutex;							///< EnsureDerived 首次构建的并发保护（★ 快路径 = 无锁 bool 读，只有"没建过"才碰锁）。
																	///<  没预热的形状（如分块体的子形状）在窄相位里被**多个 job 线程同时**首次构建时，
																	///<  两个线程对空 Array 同时 resize ⇒ 指针撕裂/悬空 ⇒ 0xC0000005（2026-10-28 碎块场景崩溃根因）。
	mutable bool				mBorderContinues = false;				///< 本网格是连续地形的一部分（±X / ±Z 那边还有隔壁区块），见 SetBorderContinues
	mutable AABox				mDebugQueryBox = AABox();				///< 调试：最近一次窄相位查询筛选体素用的局部包围盒（默认 min>max = 无效）
	mutable uint32				mDebugQueryStamp = 0;					///< 调试：mDebugQueryBox 记录时的全局序号
	// ---- 8^3 chunk 摘要（EnsureDerived 顺带统计，窄相位剪枝用；mDerivedValid == false 时内容无效）----
	mutable Array<uint16>	mChunkSolid;				///< 每 8^3 chunk 的实心格总数（下标 = cx + cy*cw + cz*cw*ch）
	mutable Array<uint8>	mChunkLayerSolid;			///< 每 8^3 chunk 按 Y 分层的实心格数（下标 = chunkIdx * 8 + (y & 7)；
														///<  球贴地时按盒格数选遍历侧会选错，必须按实心格数选）
	mutable Array<uint64>	mSurfaceBits;				///< 表面格位图（与占用位图同布局）：1 bit/格 = 实心且 6 邻不全实心；
													///  EnsureDerived 建全量、sApplyVoxelEdit 做 O(1) 增量（mode 2 表面枚举用）
	mutable Array<uint16>	mChunkSurface;				///< 每 8^3 chunk 的表面格总数（下标同 mChunkSolid）
	mutable Array<uint8>	mChunkLayerSurface;			///< 每 8^3 chunk 按 Y 分层的表面格数（下标同 mChunkLayerSolid）
	///< 每 8^3 chunk 的**实心格紧界**：chunk 内实心格的 min/max 各轴下标（各 3bit）打包成 uint64 ——
	///< bit0-2 minX、3-5 maxX、6-8 minY、9-11 maxY、12-14 minZ、15-17 maxZ。
	///< 构建/编辑与 mChunkSolid 同步；空 chunk 的值无意义，只在 mChunkSolid != 0 时读。
	///< 窄相位 4c 用它把"候选 chunk 有实心格"精化成"实心格落在映射区间内"（格级精度）。
	mutable Array<uint64>	mChunkTight;

#ifdef JPH_DEBUG_RENDERER
	mutable DebugRenderer::GeometryRef	mGeometry;			///< 缓存的调试几何
	mutable uint			mGeometryVersion = uint(-1);	///< mGeometry 对应的 mVersion
#endif // JPH_DEBUG_RENDERER
};

JPH_NAMESPACE_END
