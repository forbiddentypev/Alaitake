#include "Core/Numerical/DataType.h"
#include "Core/Numerical/NumericalStability.h"
#include "Core/Numerical/Operations.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Numerical/TensorShape.h"
#include "Core/Result.h"
#include "Core/Status.h"
#include "Tests/TestHarness.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

template <typename T>
alaitake::Tensor MakeTensor(std::initializer_list<std::size_t> dimensions,
                            std::initializer_list<T> values) {
    const alaitake::Result<alaitake::TensorShape> shapeResult =
        alaitake::TensorShape::Create(dimensions);
    if (!shapeResult) {
        throw std::runtime_error("Test setup failed: " + shapeResult.Error().ToString());
    }

    alaitake::Result<alaitake::Tensor> tensorResult =
        alaitake::Tensor::Zeros(alaitake::DataTypeOf<T>(), shapeResult.Value());
    if (!tensorResult) {
        throw std::runtime_error("Test setup failed: " + tensorResult.Error().ToString());
    }

    alaitake::Tensor tensor = std::move(tensorResult).Value();
    if (tensor.NumElements() != values.size()) {
        throw std::runtime_error("Test setup failed: tensor element count mismatch");
    }

    T* data = tensor.Data<T>();
    std::size_t index = 0;
    for (const T value : values) {
        data[index] = value;
        ++index;
    }
    return tensor;
}

}  // namespace

using namespace alaitake;

ALAITAKE_TEST_CASE(ResultCarriesValueOrError) {
    Result<int> success = Result<int>::Success(42);
    ALAITAKE_EXPECT_TRUE(success.IsOk());
    ALAITAKE_EXPECT_TRUE(static_cast<bool>(success));
    ALAITAKE_EXPECT_EQ(success.Value(), 42);

    const Result<int> failure =
        Result<int>::Failure(Status::Failure(ErrorCode::InvalidArgument, "invalid"));
    ALAITAKE_EXPECT_FALSE(failure.IsOk());
    ALAITAKE_EXPECT_FALSE(static_cast<bool>(failure));
    ALAITAKE_EXPECT_EQ(failure.Error().Code(), ErrorCode::InvalidArgument);

    const Result<int> normalized = Result<int>::Failure(Status::Ok());
    ALAITAKE_EXPECT_EQ(normalized.Error().Code(), ErrorCode::InternalError);

    bool threwForValue = false;
    try {
        (void)failure.Value();
    } catch (const std::logic_error&) {
        threwForValue = true;
    }
    ALAITAKE_EXPECT_TRUE(threwForValue);

    bool threwForError = false;
    try {
        (void)success.Error();
    } catch (const std::logic_error&) {
        threwForError = true;
    }
    ALAITAKE_EXPECT_TRUE(threwForError);
}

ALAITAKE_TEST_CASE(DataTypeDescriptorsAreConsistent) {
    ALAITAKE_EXPECT_EQ(DataTypeSize(DataType::Float32), std::size_t{4});
    ALAITAKE_EXPECT_EQ(DataTypeSize(DataType::Float64), std::size_t{8});
    ALAITAKE_EXPECT_EQ(DataTypeSize(DataType::Int32), std::size_t{4});
    ALAITAKE_EXPECT_EQ(DataTypeSize(DataType::Int64), std::size_t{8});
    ALAITAKE_EXPECT_EQ(DataTypeSize(DataType::UInt8), std::size_t{1});
    ALAITAKE_EXPECT_EQ(DataTypeSize(static_cast<DataType>(999)), std::size_t{0});

    ALAITAKE_EXPECT_EQ(ToString(DataType::Float32), std::string_view("Float32"));
    ALAITAKE_EXPECT_EQ(ToString(DataType::Float64), std::string_view("Float64"));
    ALAITAKE_EXPECT_EQ(ToString(DataType::Int32), std::string_view("Int32"));
    ALAITAKE_EXPECT_EQ(ToString(DataType::Int64), std::string_view("Int64"));
    ALAITAKE_EXPECT_EQ(ToString(DataType::UInt8), std::string_view("UInt8"));
    ALAITAKE_EXPECT_EQ(ToString(static_cast<DataType>(999)), std::string_view("Unknown"));

    ALAITAKE_EXPECT_TRUE(IsFloatingDataType(DataType::Float32));
    ALAITAKE_EXPECT_TRUE(IsFloatingDataType(DataType::Float64));
    ALAITAKE_EXPECT_FALSE(IsFloatingDataType(DataType::Int32));
    ALAITAKE_EXPECT_FALSE(IsFloatingDataType(DataType::Int64));
    ALAITAKE_EXPECT_FALSE(IsFloatingDataType(DataType::UInt8));
}

ALAITAKE_TEST_CASE(TensorShapeComputesStridesAndOffsets) {
    const Result<TensorShape> shapeResult = TensorShape::Create({2, 3, 4});
    ALAITAKE_EXPECT_TRUE(shapeResult.IsOk());
    const TensorShape& shape = shapeResult.Value();
    ALAITAKE_EXPECT_EQ(shape.Rank(), std::size_t{3});
    ALAITAKE_EXPECT_EQ(shape.Dimension(0), std::size_t{2});
    ALAITAKE_EXPECT_EQ(shape.Dimension(1), std::size_t{3});
    ALAITAKE_EXPECT_EQ(shape.Dimension(2), std::size_t{4});
    ALAITAKE_EXPECT_EQ(shape.NumElements(), std::size_t{24});
    ALAITAKE_EXPECT_FALSE(shape.IsScalar());
    ALAITAKE_EXPECT_EQ(shape.Strides()[0], std::size_t{12});
    ALAITAKE_EXPECT_EQ(shape.Strides()[1], std::size_t{4});
    ALAITAKE_EXPECT_EQ(shape.Strides()[2], std::size_t{1});

    std::size_t offset = 0;
    Status status = shape.ComputeOffset({1, 2, 3}, offset);
    ALAITAKE_EXPECT_TRUE(status.IsOk());
    ALAITAKE_EXPECT_EQ(offset, std::size_t{23});

    status = shape.ComputeOffset({2, 0, 0}, offset);
    ALAITAKE_EXPECT_FALSE(status.IsOk());
    ALAITAKE_EXPECT_EQ(status.Code(), ErrorCode::OutOfRange);

    status = shape.ComputeOffset({1, 2}, offset);
    ALAITAKE_EXPECT_FALSE(status.IsOk());
    ALAITAKE_EXPECT_EQ(status.Code(), ErrorCode::InvalidArgument);

    bool threwForAxis = false;
    try {
        (void)shape.Dimension(3);
    } catch (const std::out_of_range&) {
        threwForAxis = true;
    }
    ALAITAKE_EXPECT_TRUE(threwForAxis);

    const TensorShape scalar =
        TensorShape::Create(std::initializer_list<std::size_t>{}).Value();
    ALAITAKE_EXPECT_TRUE(scalar.IsScalar());
    ALAITAKE_EXPECT_EQ(scalar.Rank(), std::size_t{0});
    ALAITAKE_EXPECT_EQ(scalar.NumElements(), std::size_t{1});
    status = scalar.ComputeOffset(std::initializer_list<std::size_t>{}, offset);
    ALAITAKE_EXPECT_TRUE(status.IsOk());
    ALAITAKE_EXPECT_EQ(offset, std::size_t{0});

    const TensorShape empty = TensorShape::Create({2, 0, 4}).Value();
    ALAITAKE_EXPECT_FALSE(empty.IsScalar());
    ALAITAKE_EXPECT_EQ(empty.NumElements(), std::size_t{0});
    status = empty.ComputeOffset({0, 0, 0}, offset);
    ALAITAKE_EXPECT_FALSE(status.IsOk());
    ALAITAKE_EXPECT_EQ(status.Code(), ErrorCode::OutOfRange);

    const std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    const Result<TensorShape> overflow = TensorShape::Create({maxSize, 2});
    ALAITAKE_EXPECT_FALSE(overflow.IsOk());
    ALAITAKE_EXPECT_EQ(overflow.Error().Code(), ErrorCode::OutOfRange);

    const Result<TensorShape> strideOverflow = TensorShape::Create({0, maxSize, maxSize});
    ALAITAKE_EXPECT_FALSE(strideOverflow.IsOk());
    ALAITAKE_EXPECT_EQ(strideOverflow.Error().Code(), ErrorCode::OutOfRange);

    const Result<TensorShape> maxShape = TensorShape::Create({maxSize});
    ALAITAKE_EXPECT_TRUE(maxShape.IsOk());
    ALAITAKE_EXPECT_EQ(maxShape.Value().NumElements(), maxSize);
}

ALAITAKE_TEST_CASE(TensorAllocatesOwnsAndRejectsInvalidAllocation) {
    const TensorShape shape = TensorShape::Create({2, 3}).Value();
    Result<Tensor> zerosResult = Tensor::Zeros(DataType::Float32, shape);
    ALAITAKE_EXPECT_TRUE(zerosResult.IsOk());
    Tensor zeros = std::move(zerosResult).Value();

    ALAITAKE_EXPECT_EQ(zeros.Type(), DataType::Float32);
    ALAITAKE_EXPECT_EQ(zeros.NumElements(), std::size_t{6});
    ALAITAKE_EXPECT_TRUE(zeros.Shape() == shape);
    ALAITAKE_EXPECT_TRUE(zeros.IsContiguous());
    ALAITAKE_EXPECT_FALSE(zeros.IsEmpty());
    ALAITAKE_EXPECT_TRUE(zeros.IsTyped<float>());
    ALAITAKE_EXPECT_FALSE(zeros.IsTyped<double>());
    ALAITAKE_EXPECT_TRUE(zeros.Data<double>() == nullptr);

    const float* zeroData = zeros.Data<float>();
    ALAITAKE_EXPECT_TRUE(zeroData != nullptr);
    for (std::size_t index = 0; index < zeros.NumElements(); ++index) {
        ALAITAKE_EXPECT_EQ(zeroData[index], 0.0F);
    }

    zeros.Data<float>()[1] = 3.5F;
    Tensor copy = zeros;
    copy.Data<float>()[1] = 7.0F;
    ALAITAKE_EXPECT_EQ(zeros.Data<float>()[1], 3.5F);
    ALAITAKE_EXPECT_EQ(copy.Data<float>()[1], 7.0F);

    Tensor moved = std::move(copy);
    ALAITAKE_EXPECT_EQ(moved.Data<float>()[1], 7.0F);
    ALAITAKE_EXPECT_TRUE(moved.Shape() == shape);

    const TensorShape emptyShape = TensorShape::Create({0, 4}).Value();
    Result<Tensor> emptyResult = Tensor::Zeros(DataType::Float64, emptyShape);
    ALAITAKE_EXPECT_TRUE(emptyResult.IsOk());
    Tensor empty = std::move(emptyResult).Value();
    ALAITAKE_EXPECT_TRUE(empty.IsEmpty());
    ALAITAKE_EXPECT_EQ(empty.NumElements(), std::size_t{0});
    ALAITAKE_EXPECT_EQ(empty.Type(), DataType::Float64);

    const TensorShape scalarShape =
        TensorShape::Create(std::initializer_list<std::size_t>{}).Value();
    Tensor scalar =
        Tensor::Zeros(DataType::Int32, scalarShape).Value();
    ALAITAKE_EXPECT_EQ(scalar.NumElements(), std::size_t{1});
    scalar.Data<std::int32_t>()[0] = -5;
    ALAITAKE_EXPECT_EQ(scalar.Data<std::int32_t>()[0], std::int32_t{-5});

    Tensor bytes = Tensor::Zeros(DataType::UInt8, shape).Value();
    ALAITAKE_EXPECT_EQ(bytes.Type(), DataType::UInt8);
    bytes.Data<std::uint8_t>()[5] = 255U;
    ALAITAKE_EXPECT_EQ(bytes.Data<std::uint8_t>()[5], std::uint8_t{255});

    Tensor longValues = Tensor::Zeros(DataType::Int64, shape).Value();
    ALAITAKE_EXPECT_EQ(longValues.Type(), DataType::Int64);

    const Result<Tensor> badType = Tensor::Zeros(static_cast<DataType>(999), shape);
    ALAITAKE_EXPECT_FALSE(badType.IsOk());
    ALAITAKE_EXPECT_EQ(badType.Error().Code(), ErrorCode::InvalidArgument);

    const TensorShape hugeShape =
        TensorShape::Create({std::numeric_limits<std::size_t>::max()}).Value();
    const Result<Tensor> huge = Tensor::Zeros(DataType::Float32, hugeShape);
    ALAITAKE_EXPECT_FALSE(huge.IsOk());
    ALAITAKE_EXPECT_EQ(huge.Error().Code(), ErrorCode::OutOfMemory);
}

ALAITAKE_TEST_CASE(ElementwiseOperationsProduceCorrectResults) {
    Tensor a = MakeTensor<float>({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F});
    Tensor b = MakeTensor<float>({2, 2}, {10.0F, 20.0F, 30.0F, 40.0F});

    const Result<Tensor> sum = Add(a, b);
    ALAITAKE_EXPECT_TRUE(sum.IsOk());
    ALAITAKE_EXPECT_TRUE(sum.Value().Shape() == a.Shape());
    ALAITAKE_EXPECT_EQ(sum.Value().Type(), DataType::Float32);
    const float* sumData = sum.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(sumData[0], 11.0, 1e-6);
    ALAITAKE_EXPECT_NEAR(sumData[1], 22.0, 1e-6);
    ALAITAKE_EXPECT_NEAR(sumData[2], 33.0, 1e-6);
    ALAITAKE_EXPECT_NEAR(sumData[3], 44.0, 1e-6);

    const Result<Tensor> product = Multiply(a, b);
    ALAITAKE_EXPECT_TRUE(product.IsOk());
    const float* productData = product.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(productData[0], 10.0, 1e-6);
    ALAITAKE_EXPECT_NEAR(productData[1], 40.0, 1e-6);
    ALAITAKE_EXPECT_NEAR(productData[2], 90.0, 1e-6);
    ALAITAKE_EXPECT_NEAR(productData[3], 160.0, 1e-6);

    const Result<Tensor> scaled = Scale(a, 2.5);
    ALAITAKE_EXPECT_TRUE(scaled.IsOk());
    const float* scaledData = scaled.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(scaledData[0], 2.5, 1e-6);
    ALAITAKE_EXPECT_NEAR(scaledData[1], 5.0, 1e-6);
    ALAITAKE_EXPECT_NEAR(scaledData[2], 7.5, 1e-6);
    ALAITAKE_EXPECT_NEAR(scaledData[3], 10.0, 1e-6);

    Tensor doubleA = MakeTensor<double>({2}, {1.5, -2.0});
    Tensor doubleB = MakeTensor<double>({2}, {2.0, 0.5});
    const Result<Tensor> doubleSum = Add(doubleA, doubleB);
    ALAITAKE_EXPECT_TRUE(doubleSum.IsOk());
    ALAITAKE_EXPECT_EQ(doubleSum.Value().Type(), DataType::Float64);
    ALAITAKE_EXPECT_NEAR(doubleSum.Value().Data<double>()[0], 3.5, 1e-12);
    ALAITAKE_EXPECT_NEAR(doubleSum.Value().Data<double>()[1], -1.5, 1e-12);
    const Result<Tensor> doubleScaled = Scale(doubleA, -2.0);
    ALAITAKE_EXPECT_TRUE(doubleScaled.IsOk());
    ALAITAKE_EXPECT_NEAR(doubleScaled.Value().Data<double>()[0], -3.0, 1e-12);
    ALAITAKE_EXPECT_NEAR(doubleScaled.Value().Data<double>()[1], 4.0, 1e-12);

    const TensorShape emptyShape = TensorShape::Create({0}).Value();
    Tensor emptyA = Tensor::Zeros(DataType::Float32, emptyShape).Value();
    Tensor emptyB = Tensor::Zeros(DataType::Float32, emptyShape).Value();
    const Result<Tensor> emptySum = Add(emptyA, emptyB);
    ALAITAKE_EXPECT_TRUE(emptySum.IsOk());
    ALAITAKE_EXPECT_TRUE(emptySum.Value().IsEmpty());

    Tensor otherShape = MakeTensor<float>({4}, {1.0F, 2.0F, 3.0F, 4.0F});
    const Result<Tensor> shapeMismatch = Add(a, otherShape);
    ALAITAKE_EXPECT_FALSE(shapeMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(shapeMismatch.Error().Code(), ErrorCode::InvalidArgument);

    const Result<Tensor> multiplyMismatch = Multiply(a, otherShape);
    ALAITAKE_EXPECT_FALSE(multiplyMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(multiplyMismatch.Error().Code(), ErrorCode::InvalidArgument);

    const Result<Tensor> typeMismatch = Add(a, doubleA);
    ALAITAKE_EXPECT_FALSE(typeMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(typeMismatch.Error().Code(), ErrorCode::InvalidArgument);

    Tensor intTensor = MakeTensor<std::int32_t>({2, 2}, {1, 2, 3, 4});
    const Result<Tensor> unsupportedAdd = Add(intTensor, intTensor);
    ALAITAKE_EXPECT_FALSE(unsupportedAdd.IsOk());
    ALAITAKE_EXPECT_EQ(unsupportedAdd.Error().Code(), ErrorCode::NotSupported);

    const Result<Tensor> unsupportedScale = Scale(intTensor, 2.0);
    ALAITAKE_EXPECT_FALSE(unsupportedScale.IsOk());
    ALAITAKE_EXPECT_EQ(unsupportedScale.Error().Code(), ErrorCode::NotSupported);
}

ALAITAKE_TEST_CASE(MatrixMultiplyAndDotProduceCorrectResults) {
    Tensor left = MakeTensor<float>({2, 3}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
    Tensor right = MakeTensor<float>({3, 2}, {7.0F, 8.0F, 9.0F, 10.0F, 11.0F, 12.0F});

    const Result<Tensor> product = MatrixMultiply(left, right);
    ALAITAKE_EXPECT_TRUE(product.IsOk());
    ALAITAKE_EXPECT_TRUE(product.Value().Shape() == TensorShape::Create({2, 2}).Value());
    const float* productData = product.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(productData[0], 58.0, 1e-5);
    ALAITAKE_EXPECT_NEAR(productData[1], 64.0, 1e-5);
    ALAITAKE_EXPECT_NEAR(productData[2], 139.0, 1e-5);
    ALAITAKE_EXPECT_NEAR(productData[3], 154.0, 1e-5);

    Tensor doubleLeft = MakeTensor<double>({1, 2}, {2.0, 3.0});
    Tensor doubleRight = MakeTensor<double>({2, 1}, {4.0, 5.0});
    const Result<Tensor> doubleProduct = MatrixMultiply(doubleLeft, doubleRight);
    ALAITAKE_EXPECT_TRUE(doubleProduct.IsOk());
    ALAITAKE_EXPECT_NEAR(doubleProduct.Value().Data<double>()[0], 23.0, 1e-12);

    Tensor zeroLeft =
        Tensor::Zeros(DataType::Float32, TensorShape::Create({2, 0}).Value()).Value();
    Tensor zeroRight =
        Tensor::Zeros(DataType::Float32, TensorShape::Create({0, 3}).Value()).Value();
    const Result<Tensor> zeroProduct = MatrixMultiply(zeroLeft, zeroRight);
    ALAITAKE_EXPECT_TRUE(zeroProduct.IsOk());
    ALAITAKE_EXPECT_TRUE(zeroProduct.Value().Shape() ==
                         TensorShape::Create({2, 3}).Value());
    for (std::size_t index = 0; index < zeroProduct.Value().NumElements(); ++index) {
        ALAITAKE_EXPECT_EQ(zeroProduct.Value().Data<float>()[index], 0.0F);
    }

    Tensor zeroRows =
        Tensor::Zeros(DataType::Float32, TensorShape::Create({0, 3}).Value()).Value();
    const Result<Tensor> emptyProduct = MatrixMultiply(zeroRows, right);
    ALAITAKE_EXPECT_TRUE(emptyProduct.IsOk());
    ALAITAKE_EXPECT_TRUE(emptyProduct.Value().Shape() ==
                         TensorShape::Create({0, 2}).Value());
    ALAITAKE_EXPECT_TRUE(emptyProduct.Value().IsEmpty());

    Tensor vectorA = MakeTensor<float>({3}, {1.0F, 2.0F, 3.0F});
    Tensor vectorB = MakeTensor<float>({3}, {4.0F, 5.0F, 6.0F});
    const Result<Tensor> dot = Dot(vectorA, vectorB);
    ALAITAKE_EXPECT_TRUE(dot.IsOk());
    ALAITAKE_EXPECT_TRUE(dot.Value().Shape().IsScalar());
    ALAITAKE_EXPECT_EQ(dot.Value().NumElements(), std::size_t{1});
    ALAITAKE_EXPECT_NEAR(dot.Value().Data<float>()[0], 32.0, 1e-5);

    Tensor doubleVectorA = MakeTensor<double>({3}, {1.5, -2.0, 4.0});
    Tensor doubleVectorB = MakeTensor<double>({3}, {2.0, 0.5, 1.0});
    const Result<Tensor> doubleDot = Dot(doubleVectorA, doubleVectorB);
    ALAITAKE_EXPECT_TRUE(doubleDot.IsOk());
    ALAITAKE_EXPECT_NEAR(doubleDot.Value().Data<double>()[0], 6.0, 1e-12);

    Tensor emptyVectorA =
        Tensor::Zeros(DataType::Float32, TensorShape::Create({0}).Value()).Value();
    Tensor emptyVectorB =
        Tensor::Zeros(DataType::Float32, TensorShape::Create({0}).Value()).Value();
    const Result<Tensor> emptyDot = Dot(emptyVectorA, emptyVectorB);
    ALAITAKE_EXPECT_TRUE(emptyDot.IsOk());
    ALAITAKE_EXPECT_TRUE(emptyDot.Value().Shape().IsScalar());
    ALAITAKE_EXPECT_EQ(emptyDot.Value().Data<float>()[0], 0.0F);

    const Result<Tensor> rankError = MatrixMultiply(vectorA, right);
    ALAITAKE_EXPECT_FALSE(rankError.IsOk());
    ALAITAKE_EXPECT_EQ(rankError.Error().Code(), ErrorCode::InvalidArgument);

    Tensor wrongInner =
        MakeTensor<float>({4, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F});
    const Result<Tensor> innerError = MatrixMultiply(left, wrongInner);
    ALAITAKE_EXPECT_FALSE(innerError.IsOk());
    ALAITAKE_EXPECT_EQ(innerError.Error().Code(), ErrorCode::InvalidArgument);

    const Result<Tensor> dotRankError = Dot(left, right);
    ALAITAKE_EXPECT_FALSE(dotRankError.IsOk());
    ALAITAKE_EXPECT_EQ(dotRankError.Error().Code(), ErrorCode::InvalidArgument);

    Tensor shorterVector = MakeTensor<float>({2}, {1.0F, 2.0F});
    const Result<Tensor> dotLengthError = Dot(vectorA, shorterVector);
    ALAITAKE_EXPECT_FALSE(dotLengthError.IsOk());
    ALAITAKE_EXPECT_EQ(dotLengthError.Error().Code(), ErrorCode::InvalidArgument);

    Tensor intVector = MakeTensor<std::int32_t>({3}, {1, 2, 3});
    const Result<Tensor> dotTypeError = Dot(vectorA, intVector);
    ALAITAKE_EXPECT_FALSE(dotTypeError.IsOk());
    ALAITAKE_EXPECT_EQ(dotTypeError.Error().Code(), ErrorCode::NotSupported);
}

ALAITAKE_TEST_CASE(LogSumExpIsNumericallyStable) {
    const float basicValues[] = {0.0F, 0.0F};
    const Result<float> basic =
        LogSumExp(std::span<const float>(basicValues, 2));
    ALAITAKE_EXPECT_TRUE(basic.IsOk());
    ALAITAKE_EXPECT_NEAR(basic.Value(), std::log(2.0), 1e-6);

    const float largeValues[] = {1000.0F, 1000.0F};
    const Result<float> large =
        LogSumExp(std::span<const float>(largeValues, 2));
    ALAITAKE_EXPECT_TRUE(large.IsOk());
    ALAITAKE_EXPECT_TRUE(std::isfinite(large.Value()));
    ALAITAKE_EXPECT_NEAR(large.Value(), 1000.0 + std::log(2.0), 1e-3);

    const float positiveInfinity = std::numeric_limits<float>::infinity();
    const float negativeInfinity = -positiveInfinity;

    const float negativeInfinityValues[] = {negativeInfinity, negativeInfinity};
    const Result<float> negativeInfinityResult =
        LogSumExp(std::span<const float>(negativeInfinityValues, 2));
    ALAITAKE_EXPECT_TRUE(negativeInfinityResult.IsOk());
    ALAITAKE_EXPECT_TRUE(std::isinf(negativeInfinityResult.Value()));
    ALAITAKE_EXPECT_TRUE(negativeInfinityResult.Value() < 0.0F);

    const float positiveInfinityValues[] = {positiveInfinity, 1.0F};
    const Result<float> positiveInfinityResult =
        LogSumExp(std::span<const float>(positiveInfinityValues, 2));
    ALAITAKE_EXPECT_TRUE(positiveInfinityResult.IsOk());
    ALAITAKE_EXPECT_TRUE(std::isinf(positiveInfinityResult.Value()));
    ALAITAKE_EXPECT_TRUE(positiveInfinityResult.Value() > 0.0F);

    const float nanValues[] = {1.0F, std::numeric_limits<float>::quiet_NaN()};
    const Result<float> nanResult = LogSumExp(std::span<const float>(nanValues, 2));
    ALAITAKE_EXPECT_TRUE(nanResult.IsOk());
    ALAITAKE_EXPECT_TRUE(std::isnan(nanResult.Value()));

    const double doubleValues[] = {1.0, 2.0};
    const Result<double> doubleResult =
        LogSumExp(std::span<const double>(doubleValues, 2));
    ALAITAKE_EXPECT_TRUE(doubleResult.IsOk());
    ALAITAKE_EXPECT_NEAR(doubleResult.Value(),
                         std::log(std::exp(1.0) + std::exp(2.0)), 1e-12);

    const Result<float> empty = LogSumExp(std::span<const float>());
    ALAITAKE_EXPECT_FALSE(empty.IsOk());
    ALAITAKE_EXPECT_EQ(empty.Error().Code(), ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(SoftmaxNormalizesSlicesAndHandlesExtremes) {
    Tensor vector = MakeTensor<float>({3}, {1.0F, 2.0F, 3.0F});
    const Result<Tensor> vectorResult = Softmax(vector);
    ALAITAKE_EXPECT_TRUE(vectorResult.IsOk());
    const float* vectorData = vectorResult.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(vectorData[0], 0.090030573, 1e-5);
    ALAITAKE_EXPECT_NEAR(vectorData[1], 0.244728471, 1e-5);
    ALAITAKE_EXPECT_NEAR(vectorData[2], 0.665240955, 1e-5);
    ALAITAKE_EXPECT_NEAR(vectorData[0] + vectorData[1] + vectorData[2], 1.0, 1e-6);

    Tensor matrix = MakeTensor<float>({2, 2}, {1000.0F, 1000.0F, 0.0F, 0.0F});
    const Result<Tensor> matrixResult = Softmax(matrix);
    ALAITAKE_EXPECT_TRUE(matrixResult.IsOk());
    const float* matrixData = matrixResult.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(matrixData[0], 0.5, 1e-6);
    ALAITAKE_EXPECT_NEAR(matrixData[1], 0.5, 1e-6);
    ALAITAKE_EXPECT_NEAR(matrixData[2], 0.5, 1e-6);
    ALAITAKE_EXPECT_NEAR(matrixData[3], 0.5, 1e-6);

    const float negativeInfinity = -std::numeric_limits<float>::infinity();
    Tensor masked =
        MakeTensor<float>({3}, {negativeInfinity, 0.0F, 0.0F});
    const Result<Tensor> maskedResult = Softmax(masked);
    ALAITAKE_EXPECT_TRUE(maskedResult.IsOk());
    const float* maskedData = maskedResult.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(maskedData[0], 0.0, 1e-7);
    ALAITAKE_EXPECT_NEAR(maskedData[1], 0.5, 1e-6);
    ALAITAKE_EXPECT_NEAR(maskedData[2], 0.5, 1e-6);

    Tensor doubleVector = MakeTensor<double>({2}, {0.0, 0.0});
    const Result<Tensor> doubleResult = Softmax(doubleVector);
    ALAITAKE_EXPECT_TRUE(doubleResult.IsOk());
    ALAITAKE_EXPECT_EQ(doubleResult.Value().Type(), DataType::Float64);
    ALAITAKE_EXPECT_NEAR(doubleResult.Value().Data<double>()[0], 0.5, 1e-12);
    ALAITAKE_EXPECT_NEAR(doubleResult.Value().Data<double>()[1], 0.5, 1e-12);

    Tensor empty =
        Tensor::Zeros(DataType::Float32, TensorShape::Create({0, 3}).Value()).Value();
    const Result<Tensor> emptyResult = Softmax(empty);
    ALAITAKE_EXPECT_TRUE(emptyResult.IsOk());
    ALAITAKE_EXPECT_TRUE(emptyResult.Value().IsEmpty());

    const float positiveInfinity = std::numeric_limits<float>::infinity();
    Tensor positiveInfinityTensor = MakeTensor<float>({2}, {positiveInfinity, 0.0F});
    const Result<Tensor> positiveInfinityResult = Softmax(positiveInfinityTensor);
    ALAITAKE_EXPECT_FALSE(positiveInfinityResult.IsOk());
    ALAITAKE_EXPECT_EQ(positiveInfinityResult.Error().Code(), ErrorCode::InvalidArgument);

    Tensor allNegativeInfinity =
        MakeTensor<float>({2}, {negativeInfinity, negativeInfinity});
    const Result<Tensor> allNegativeInfinityResult = Softmax(allNegativeInfinity);
    ALAITAKE_EXPECT_FALSE(allNegativeInfinityResult.IsOk());
    ALAITAKE_EXPECT_EQ(allNegativeInfinityResult.Error().Code(),
                       ErrorCode::InvalidArgument);

    Tensor nanTensor = MakeTensor<float>({2}, {1.0F, std::numeric_limits<float>::quiet_NaN()});
    const Result<Tensor> nanResult = Softmax(nanTensor);
    ALAITAKE_EXPECT_FALSE(nanResult.IsOk());
    ALAITAKE_EXPECT_EQ(nanResult.Error().Code(), ErrorCode::InvalidArgument);

    Tensor scalar =
        Tensor::Zeros(DataType::Float32,
                      TensorShape::Create(std::initializer_list<std::size_t>{}).Value())
            .Value();
    const Result<Tensor> scalarResult = Softmax(scalar);
    ALAITAKE_EXPECT_FALSE(scalarResult.IsOk());
    ALAITAKE_EXPECT_EQ(scalarResult.Error().Code(), ErrorCode::InvalidArgument);

    Tensor intTensor = MakeTensor<std::int32_t>({2}, {1, 2});
    const Result<Tensor> intResult = Softmax(intTensor);
    ALAITAKE_EXPECT_FALSE(intResult.IsOk());
    ALAITAKE_EXPECT_EQ(intResult.Error().Code(), ErrorCode::NotSupported);
}
