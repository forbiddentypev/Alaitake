#include "Training/Gradients/ComputationalGraph.h"

#include "Core/Numerical/Operations.h"
#include "Training/Gradients/GraphInternal.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace alaitake {

GraphNode::GraphNode(Tensor inputValue, bool requiresGrad)
    : requiresGradient(requiresGrad), mOwnedValue(std::move(inputValue)) {}

GraphNode::GraphNode(Tensor* externalValue, bool requiresGrad)
    : requiresGradient(requiresGrad), mExternalValue(externalValue) {}

const Tensor& GraphNode::Value() const noexcept {
    return mExternalValue != nullptr ? *mExternalValue : *mOwnedValue;
}

Tensor& GraphNode::MutableValue() noexcept {
    return mExternalValue != nullptr ? *mExternalValue : *mOwnedValue;
}

Status GraphNode::StoreGradient(const Tensor& contribution) {
    if (!gradient.has_value()) {
        gradient.emplace(contribution);
        return Status::Ok();
    }
    NumericalResult sum = alaitake::Add(*gradient, contribution);
    if (!sum) {
        return sum.Error();
    }
    gradient.emplace(std::move(sum).Value());
    return Status::Ok();
}

Status AccumulateGraphGradient(GradientMap& gradients,
                               GraphNode* node,
                               const Tensor& contribution) {
    if (node == nullptr || !node->requiresGradient) {
        return Status::Ok();
    }

    auto existing = gradients.find(node);
    if (existing == gradients.end()) {
        gradients.emplace(node, contribution);
        return Status::Ok();
    }

    NumericalResult sum = alaitake::Add(existing->second, contribution);
    if (!sum) {
        return sum.Error();
    }
    existing->second = std::move(sum).Value();
    return Status::Ok();
}

Result<Variable> MakeOperation(Tensor value,
                               std::vector<std::shared_ptr<GraphNode>> inputs,
                               BackwardFunction backward) {
    bool requiresGradient = false;
    for (const std::shared_ptr<GraphNode>& input : inputs) {
        if (input->requiresGradient) {
            requiresGradient = true;
            break;
        }
    }

    auto node = std::make_shared<GraphNode>(std::move(value), requiresGradient);
    node->inputs = std::move(inputs);
    if (requiresGradient) {
        node->backward = std::move(backward);
    }
    return AutodiffAccess::Make(std::move(node));
}

namespace {

void VisitNode(GraphNode* node,
               std::unordered_set<GraphNode*>& visited,
               std::vector<GraphNode*>& order) {
    if (node == nullptr || !node->requiresGradient) {
        return;
    }
    if (!visited.insert(node).second) {
        return;
    }
    for (const std::shared_ptr<GraphNode>& input : node->inputs) {
        VisitNode(input.get(), visited, order);
    }
    order.push_back(node);
}

Status MatrixMultiplyBackwardDispatch(const Tensor& outputGradient,
                                      const Tensor& leftValue,
                                      const Tensor& rightValue,
                                      GraphNode* leftNode,
                                      GraphNode* rightNode,
                                      GradientMap& gradients);

template <typename T>
Status MatrixMultiplyBackwardTyped(const Tensor& outputGradient,
                                   const Tensor& leftValue,
                                   const Tensor& rightValue,
                                   GraphNode* leftNode,
                                   GraphNode* rightNode,
                                   GradientMap& gradients) {
    const std::size_t rows = leftValue.Shape().Dimension(0);
    const std::size_t inner = leftValue.Shape().Dimension(1);
    const std::size_t columns = rightValue.Shape().Dimension(1);

    const T* gradientData = outputGradient.Data<T>();
    const T* leftData = leftValue.Data<T>();
    const T* rightData = rightValue.Data<T>();

    if (leftNode->requiresGradient) {
        Result<Tensor> leftGradResult =
            Tensor::Zeros(leftValue.Type(), leftValue.Shape());
        if (!leftGradResult) {
            return leftGradResult.Error();
        }
        Tensor leftGrad = std::move(leftGradResult).Value();
        T* leftGradData = leftGrad.Data<T>();
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t k = 0; k < inner; ++k) {
                T sum = static_cast<T>(0);
                for (std::size_t column = 0; column < columns; ++column) {
                    sum += gradientData[row * columns + column] *
                           rightData[k * columns + column];
                }
                leftGradData[row * inner + k] = sum;
            }
        }
        Status status = AccumulateGraphGradient(gradients, leftNode, leftGrad);
        if (!status) {
            return status;
        }
    }

    if (rightNode->requiresGradient) {
        Result<Tensor> rightGradResult =
            Tensor::Zeros(rightValue.Type(), rightValue.Shape());
        if (!rightGradResult) {
            return rightGradResult.Error();
        }
        Tensor rightGrad = std::move(rightGradResult).Value();
        T* rightGradData = rightGrad.Data<T>();
        for (std::size_t k = 0; k < inner; ++k) {
            for (std::size_t column = 0; column < columns; ++column) {
                T sum = static_cast<T>(0);
                for (std::size_t row = 0; row < rows; ++row) {
                    sum += leftData[row * inner + k] *
                           gradientData[row * columns + column];
                }
                rightGradData[k * columns + column] = sum;
            }
        }
        Status status = AccumulateGraphGradient(gradients, rightNode, rightGrad);
        if (!status) {
            return status;
        }
    }

    return Status::Ok();
}

Status MatrixMultiplyBackwardDispatch(const Tensor& outputGradient,
                                      const Tensor& leftValue,
                                      const Tensor& rightValue,
                                      GraphNode* leftNode,
                                      GraphNode* rightNode,
                                      GradientMap& gradients) {
    switch (leftValue.Type()) {
        case DataType::Float32:
            return MatrixMultiplyBackwardTyped<float>(outputGradient, leftValue,
                                                      rightValue, leftNode,
                                                      rightNode, gradients);
        case DataType::Float64:
            return MatrixMultiplyBackwardTyped<double>(outputGradient, leftValue,
                                                       rightValue, leftNode,
                                                       rightNode, gradients);
        default:
            break;
    }
    return Status::Failure(ErrorCode::NotSupported,
                           "MatrixMultiply requires Float32 or Float64 tensors");
}

template <typename T>
Status DotBackwardTyped(const Tensor& gradient,
                        const Tensor& leftValue,
                        const Tensor& rightValue,
                        GraphNode* leftNode,
                        GraphNode* rightNode,
                        GradientMap& gradients) {
    const T scalarGradient = gradient.Data<T>()[0];
    const std::size_t count = leftValue.NumElements();
    const T* leftData = leftValue.Data<T>();
    const T* rightData = rightValue.Data<T>();

    if (leftNode->requiresGradient) {
        Result<Tensor> leftGradResult =
            Tensor::Zeros(leftValue.Type(), leftValue.Shape());
        if (!leftGradResult) {
            return leftGradResult.Error();
        }
        Tensor leftGrad = std::move(leftGradResult).Value();
        T* leftGradData = leftGrad.Data<T>();
        for (std::size_t index = 0; index < count; ++index) {
            leftGradData[index] = scalarGradient * rightData[index];
        }
        Status status = AccumulateGraphGradient(gradients, leftNode, leftGrad);
        if (!status) {
            return status;
        }
    }

    if (rightNode->requiresGradient) {
        Result<Tensor> rightGradResult =
            Tensor::Zeros(rightValue.Type(), rightValue.Shape());
        if (!rightGradResult) {
            return rightGradResult.Error();
        }
        Tensor rightGrad = std::move(rightGradResult).Value();
        T* rightGradData = rightGrad.Data<T>();
        for (std::size_t index = 0; index < count; ++index) {
            rightGradData[index] = scalarGradient * leftData[index];
        }
        Status status = AccumulateGraphGradient(gradients, rightNode, rightGrad);
        if (!status) {
            return status;
        }
    }

    return Status::Ok();
}

Status DotBackwardDispatch(const Tensor& gradient,
                           const Tensor& leftValue,
                           const Tensor& rightValue,
                           GraphNode* leftNode,
                           GraphNode* rightNode,
                           GradientMap& gradients) {
    switch (leftValue.Type()) {
        case DataType::Float32:
            return DotBackwardTyped<float>(gradient, leftValue, rightValue,
                                           leftNode, rightNode, gradients);
        case DataType::Float64:
            return DotBackwardTyped<double>(gradient, leftValue, rightValue,
                                            leftNode, rightNode, gradients);
        default:
            break;
    }
    return Status::Failure(ErrorCode::NotSupported,
                           "Dot requires Float32 or Float64 tensors");
}

Result<Tensor> SumValue(const Tensor& input) {
    Result<TensorShape> shapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{});
    if (!shapeResult) {
        return Result<Tensor>::Failure(shapeResult.Error());
    }
    Result<Tensor> outputResult =
        Tensor::Zeros(input.Type(), shapeResult.Value());
    if (!outputResult) {
        return outputResult;
    }

    Tensor output = std::move(outputResult).Value();
    const std::size_t count = input.NumElements();
    if (input.IsTyped<float>()) {
        const float* data = input.Data<float>();
        double sum = 0.0;
        for (std::size_t index = 0; index < count; ++index) {
            sum += static_cast<double>(data[index]);
        }
        output.Data<float>()[0] = static_cast<float>(sum);
        return Result<Tensor>::Success(std::move(output));
    }
    if (input.IsTyped<double>()) {
        const double* data = input.Data<double>();
        double sum = 0.0;
        for (std::size_t index = 0; index < count; ++index) {
            sum += data[index];
        }
        output.Data<double>()[0] = sum;
        return Result<Tensor>::Success(std::move(output));
    }
    return Result<Tensor>::Failure(Status::Failure(
        ErrorCode::NotSupported, "Sum requires a Float32 or Float64 tensor"));
}

template <typename T>
Status SumBackwardTyped(const Tensor& gradient,
                        const Tensor& input,
                        GraphNode* inputNode,
                        GradientMap& gradients) {
    Result<Tensor> inputGradResult = Tensor::Zeros(input.Type(), input.Shape());
    if (!inputGradResult) {
        return inputGradResult.Error();
    }
    Tensor inputGrad = std::move(inputGradResult).Value();
    const T scalarGradient = gradient.Data<T>()[0];
    T* gradData = inputGrad.Data<T>();
    const std::size_t count = input.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        gradData[index] = scalarGradient;
    }
    return AccumulateGraphGradient(gradients, inputNode, inputGrad);
}

Status SumBackwardDispatch(const Tensor& gradient,
                           const Tensor& input,
                           GraphNode* inputNode,
                           GradientMap& gradients) {
    switch (input.Type()) {
        case DataType::Float32:
            return SumBackwardTyped<float>(gradient, input, inputNode, gradients);
        case DataType::Float64:
            return SumBackwardTyped<double>(gradient, input, inputNode, gradients);
        default:
            break;
    }
    return Status::Failure(ErrorCode::NotSupported,
                           "Sum requires Float32 or Float64 tensors");
}

Result<Tensor> ReluValue(const Tensor& input) {
    Result<Tensor> outputResult = Tensor::Zeros(input.Type(), input.Shape());
    if (!outputResult) {
        return outputResult;
    }
    Tensor output = std::move(outputResult).Value();
    const std::size_t count = input.NumElements();

    if (input.IsTyped<float>()) {
        const float* inputData = input.Data<float>();
        float* outputData = output.Data<float>();
        for (std::size_t index = 0; index < count; ++index) {
            outputData[index] = inputData[index] > 0.0F ? inputData[index] : 0.0F;
        }
        return Result<Tensor>::Success(std::move(output));
    }
    if (input.IsTyped<double>()) {
        const double* inputData = input.Data<double>();
        double* outputData = output.Data<double>();
        for (std::size_t index = 0; index < count; ++index) {
            outputData[index] = inputData[index] > 0.0 ? inputData[index] : 0.0;
        }
        return Result<Tensor>::Success(std::move(output));
    }
    return Result<Tensor>::Failure(Status::Failure(
        ErrorCode::NotSupported, "Relu requires a Float32 or Float64 tensor"));
}

template <typename T>
Status ReluBackwardTyped(const Tensor& gradient,
                         const Tensor& input,
                         GraphNode* inputNode,
                         GradientMap& gradients) {
    Result<Tensor> inputGradResult = Tensor::Zeros(input.Type(), input.Shape());
    if (!inputGradResult) {
        return inputGradResult.Error();
    }
    Tensor inputGrad = std::move(inputGradResult).Value();
    const T* gradientData = gradient.Data<T>();
    const T* inputData = input.Data<T>();
    T* gradData = inputGrad.Data<T>();
    const std::size_t count = input.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        gradData[index] = inputData[index] > static_cast<T>(0)
                              ? gradientData[index]
                              : static_cast<T>(0);
    }
    return AccumulateGraphGradient(gradients, inputNode, inputGrad);
}

Status ReluBackwardDispatch(const Tensor& gradient,
                            const Tensor& input,
                            GraphNode* inputNode,
                            GradientMap& gradients) {
    switch (input.Type()) {
        case DataType::Float32:
            return ReluBackwardTyped<float>(gradient, input, inputNode, gradients);
        case DataType::Float64:
            return ReluBackwardTyped<double>(gradient, input, inputNode, gradients);
        default:
            break;
    }
    return Status::Failure(ErrorCode::NotSupported,
                           "Relu requires Float32 or Float64 tensors");
}

}  // namespace

Variable::Variable(std::shared_ptr<GraphNode> node) : mNode(std::move(node)) {}

Result<Variable> CreateParameter(Tensor value) {
    if (!IsFloatingDataType(value.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Parameters require a Float32 or Float64 tensor"));
    }
    auto node = std::make_shared<GraphNode>(std::move(value), true);
    return AutodiffAccess::Make(std::move(node));
}

Result<Variable> BindParameter(Tensor& value) {
    if (!IsFloatingDataType(value.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Bound parameters require a Float32 or Float64 tensor"));
    }
    auto node = std::make_shared<GraphNode>(&value, true);
    return AutodiffAccess::Make(std::move(node));
}

Result<Variable> CreateConstant(Tensor value) {
    if (!IsFloatingDataType(value.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Constants require a Float32 or Float64 tensor"));
    }
    auto node = std::make_shared<GraphNode>(std::move(value), false);
    return AutodiffAccess::Make(std::move(node));
}

const Tensor& Variable::Value() const noexcept {
    return mNode->Value();
}

Tensor& Variable::MutableValue() noexcept {
    return mNode->MutableValue();
}

bool Variable::RequiresGradient() const noexcept {
    return mNode->requiresGradient;
}

bool Variable::HasGradient() const noexcept {
    return mNode->gradient.has_value();
}

const Tensor& Variable::Gradient() const {
    if (!mNode->gradient.has_value()) {
        throw std::logic_error("Variable has no gradient");
    }
    return *mNode->gradient;
}

Tensor* Variable::MutableGradient() noexcept {
    if (!mNode->gradient.has_value()) {
        return nullptr;
    }
    return &(*mNode->gradient);
}

Tensor* Variable::MutableGradient() const noexcept {
    if (!mNode->gradient.has_value()) {
        return nullptr;
    }
    return &(*mNode->gradient);
}

Status Variable::AccumulateGradient(const Tensor& gradient) {
    if (!mNode->requiresGradient) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Variable does not require gradients");
    }
    if (gradient.Type() != mNode->Value().Type() ||
        !(gradient.Shape() == mNode->Value().Shape())) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Gradient type and shape must match the variable value");
    }
    return mNode->StoreGradient(gradient);
}

void Variable::ZeroGradient() {
    mNode->gradient.reset();
}

Status Variable::Backward() const {
    GraphNode* outputNode = mNode.get();
    if (outputNode == nullptr || !outputNode->requiresGradient) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Output variable does not require gradients");
    }
    if (!outputNode->Value().Shape().IsScalar()) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Backward requires a scalar output");
    }

    std::vector<GraphNode*> order;
    std::unordered_set<GraphNode*> visited;
    VisitNode(outputNode, visited, order);

    Result<Tensor> seedResult =
        Tensor::Zeros(outputNode->Value().Type(), outputNode->Value().Shape());
    if (!seedResult) {
        return seedResult.Error();
    }
    Tensor seed = std::move(seedResult).Value();
    if (seed.IsTyped<float>()) {
        seed.Data<float>()[0] = 1.0F;
    } else if (seed.IsTyped<double>()) {
        seed.Data<double>()[0] = 1.0;
    } else {
        return Status::Failure(ErrorCode::NotSupported,
                               "Backward requires Float32 or Float64 tensors");
    }

    GradientMap gradients;
    gradients.emplace(outputNode, std::move(seed));

    for (auto iterator = order.rbegin(); iterator != order.rend(); ++iterator) {
        GraphNode* node = *iterator;
        auto found = gradients.find(node);
        if (found == gradients.end() || !node->backward) {
            continue;
        }
        Status status = node->backward(found->second, gradients);
        if (!status) {
            return status;
        }
    }

    for (auto& entry : gradients) {
        Status status = entry.first->StoreGradient(entry.second);
        if (!status) {
            return status;
        }
    }
    return Status::Ok();
}

Result<Variable> Add(const Variable& left, const Variable& right) {
    GraphNode* leftNode = AutodiffAccess::Node(left);
    GraphNode* rightNode = AutodiffAccess::Node(right);
    NumericalResult valueResult = alaitake::Add(leftNode->Value(), rightNode->Value());
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> leftShared = AutodiffAccess::SharedNode(left);
    std::shared_ptr<GraphNode> rightShared = AutodiffAccess::SharedNode(right);
    BackwardFunction backward =
        [leftShared, rightShared](const Tensor& gradient,
                                  GradientMap& gradients) -> Status {
        Status status = AccumulateGraphGradient(gradients, leftShared.get(), gradient);
        if (!status) {
            return status;
        }
        return AccumulateGraphGradient(gradients, rightShared.get(), gradient);
    };

    return MakeOperation(std::move(valueResult).Value(),
                         {leftShared, rightShared}, std::move(backward));
}

Result<Variable> Subtract(const Variable& left, const Variable& right) {
    Result<Variable> negated = Scale(right, -1.0);
    if (!negated) {
        return Result<Variable>::Failure(negated.Error());
    }
    return Add(left, negated.Value());
}

Result<Variable> Multiply(const Variable& left, const Variable& right) {
    GraphNode* leftNode = AutodiffAccess::Node(left);
    GraphNode* rightNode = AutodiffAccess::Node(right);
    NumericalResult valueResult =
        alaitake::Multiply(leftNode->Value(), rightNode->Value());
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> leftShared = AutodiffAccess::SharedNode(left);
    std::shared_ptr<GraphNode> rightShared = AutodiffAccess::SharedNode(right);
    BackwardFunction backward =
        [leftShared, rightShared](const Tensor& gradient,
                                  GradientMap& gradients) -> Status {
        if (leftShared->requiresGradient) {
            NumericalResult leftGrad =
                alaitake::Multiply(gradient, rightShared->Value());
            if (!leftGrad) {
                return leftGrad.Error();
            }
            Status status =
                AccumulateGraphGradient(gradients, leftShared.get(), leftGrad.Value());
            if (!status) {
                return status;
            }
        }
        if (rightShared->requiresGradient) {
            NumericalResult rightGrad =
                alaitake::Multiply(gradient, leftShared->Value());
            if (!rightGrad) {
                return rightGrad.Error();
            }
            return AccumulateGraphGradient(gradients, rightShared.get(),
                                           rightGrad.Value());
        }
        return Status::Ok();
    };

    return MakeOperation(std::move(valueResult).Value(),
                         {leftShared, rightShared}, std::move(backward));
}

Result<Variable> Scale(const Variable& input, double factor) {
    GraphNode* inputNode = AutodiffAccess::Node(input);
    NumericalResult valueResult = alaitake::Scale(inputNode->Value(), factor);
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> inputShared = AutodiffAccess::SharedNode(input);
    BackwardFunction backward =
        [inputShared, factor](const Tensor& gradient,
                              GradientMap& gradients) -> Status {
        NumericalResult inputGrad = alaitake::Scale(gradient, factor);
        if (!inputGrad) {
            return inputGrad.Error();
        }
        return AccumulateGraphGradient(gradients, inputShared.get(),
                                       inputGrad.Value());
    };

    return MakeOperation(std::move(valueResult).Value(), {inputShared},
                         std::move(backward));
}

Result<Variable> MatrixMultiply(const Variable& left, const Variable& right) {
    GraphNode* leftNode = AutodiffAccess::Node(left);
    GraphNode* rightNode = AutodiffAccess::Node(right);
    NumericalResult valueResult =
        alaitake::MatrixMultiply(leftNode->Value(), rightNode->Value());
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> leftShared = AutodiffAccess::SharedNode(left);
    std::shared_ptr<GraphNode> rightShared = AutodiffAccess::SharedNode(right);
    BackwardFunction backward =
        [leftShared, rightShared](const Tensor& gradient,
                                  GradientMap& gradients) -> Status {
        return MatrixMultiplyBackwardDispatch(
            gradient, leftShared->Value(), rightShared->Value(), leftShared.get(),
            rightShared.get(), gradients);
    };

    return MakeOperation(std::move(valueResult).Value(),
                         {leftShared, rightShared}, std::move(backward));
}

Result<Variable> Dot(const Variable& left, const Variable& right) {
    GraphNode* leftNode = AutodiffAccess::Node(left);
    GraphNode* rightNode = AutodiffAccess::Node(right);
    NumericalResult valueResult = alaitake::Dot(leftNode->Value(), rightNode->Value());
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> leftShared = AutodiffAccess::SharedNode(left);
    std::shared_ptr<GraphNode> rightShared = AutodiffAccess::SharedNode(right);
    BackwardFunction backward =
        [leftShared, rightShared](const Tensor& gradient,
                                  GradientMap& gradients) -> Status {
        return DotBackwardDispatch(gradient, leftShared->Value(),
                                   rightShared->Value(), leftShared.get(),
                                   rightShared.get(), gradients);
    };

    return MakeOperation(std::move(valueResult).Value(),
                         {leftShared, rightShared}, std::move(backward));
}

Result<Variable> Sum(const Variable& input) {
    GraphNode* inputNode = AutodiffAccess::Node(input);
    Result<Tensor> valueResult = SumValue(inputNode->Value());
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> inputShared = AutodiffAccess::SharedNode(input);
    BackwardFunction backward =
        [inputShared](const Tensor& gradient, GradientMap& gradients) -> Status {
        return SumBackwardDispatch(gradient, inputShared->Value(),
                                   inputShared.get(), gradients);
    };

    return MakeOperation(std::move(valueResult).Value(), {inputShared},
                         std::move(backward));
}

Result<Variable> Relu(const Variable& input) {
    GraphNode* inputNode = AutodiffAccess::Node(input);
    Result<Tensor> valueResult = ReluValue(inputNode->Value());
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> inputShared = AutodiffAccess::SharedNode(input);
    BackwardFunction backward =
        [inputShared](const Tensor& gradient, GradientMap& gradients) -> Status {
        return ReluBackwardDispatch(gradient, inputShared->Value(),
                                    inputShared.get(), gradients);
    };

    return MakeOperation(std::move(valueResult).Value(), {inputShared},
                         std::move(backward));
}

}  // namespace alaitake
