%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%% 导入数据
data = xlsread('数据.xlsx','A2:E100');

%% 数据集分析
num_size = 0.8;                              % 训练集占数据集比例
num_samples = length(data);          0        % 样本个数 
num_train_s = round(num_size * num_samples); % 训练集样本个数
data_org = data(1 : num_train_s);            % 划分的用于平稳性分析数据
M = length(data_org);                        % 训练集样本个数
N = num_samples - M;                         % 测试集样本个数
f_ = size(data, 2) - 1;                      % 输入特征维度

%% 划分数据集
X_train = data(1: num_train_s, 1: f_);
Y_train = data(1: num_train_s, f_ + 1: end);

X_test = data(num_train_s + 1: end, 1: f_);
Y_test = data(num_train_s + 1: end, f_ + 1: end);

%% 粒子群算法
% 参数设置
num_particles = 30; % 粒子数量
num_variables = 2;  % 待优化参数个数（核函数参数和噪声方差）
max_iter = 100;     % 迭代次数

% 初始化粒子位置和速度
particles_position = rand(num_particles, num_variables); % 初始位置
particles_velocity = rand(num_particles, num_variables); % 初始速度 

% 设置最佳位置和适应度
global_best_position = zeros(1, num_variables);
global_best_fitness = inf;

% 粒子群算法迭代
for iter = 1:max_iter
    for i = 1:num_particles
        % 计算适应度
        [fitness, ~] = objective_function(X_train, Y_train, particles_position(i, :));
        
        % 更新个体最佳位置和适应度
        if fitness < global_best_fitness
            global_best_fitness = fitness;
            global_best_position = particles_position(i, :);
        end
    end

    fitness_history(iter) = global_best_fitness;%记录适应度

    % 更新粒子位置和速度
    w = 0.7; % 惯性权重
    c1 = 1.5; % 学习因子
    c2 = 1.5; % 学习因子
    lower_bound = [0.01 0.01];
    upper_bound = [10 10];
    for i = 1:num_particles
        r1 = rand();
        r2 = rand();
        
        % 确保参数值在合理范围内
        new_position = particles_position(i, :) + particles_velocity(i, :);
        for j = 1:num_variables
            if new_position(j) < lower_bound(j)
                new_position(j) = lower_bound(j);
            elseif new_position(j) > upper_bound(j)
                new_position(j) = upper_bound(j);
            end
        end
        new_position(isnan(new_position) | isinf(new_position)) = rand(1, sum(isnan(new_position) | isinf(new_position))) .* (upper_bound(isnan(new_position) | isinf(new_position)) - lower_bound(isnan(new_position) | isinf(new_position))) + lower_bound(isnan(new_position) | isinf(new_position));
        particles_position(i, :) = new_position;
        
        particles_velocity(i, :) = w * particles_velocity(i, :)...
            + c1 * r1 * (global_best_position - particles_position(i, :))...
            + c2 * r2 * (global_best_position - particles_position(i, :));
    end
end

%% 绘制适应度曲线
figure;
plot(1:max_iter, fitness_history, 'LineWidth', 2);
xlabel('迭代次数');
ylabel('适应度值');
title('适应度曲线');
grid on;
%% 使用优化后的超参数构建高斯过程模型
best_Scale = global_best_position(1); %最佳长度尺度
best_StdDev = global_best_position(2);%最佳信号标准差
Kernelpara = [best_Scale;best_StdDev];
gprMdl = fitrgp(X_train, Y_train, 'KernelFunction', 'squaredexponential', ...
                'Standardize', true, 'KernelParameters', Kernelpara, ...
                'OptimizeHyperparameters', 'Sigma', ...
                'HyperparameterOptimizationOptions', struct('Optimizer', 'bayesopt'));

%% 预测
[T_sim1, T_sd1, T_int1] = predict(gprMdl, X_train);
[T_sim2, T_sd2, T_int2] = predict(gprMdl, X_test);

%% 评价指标计算
%  RMSE
error1 = sqrt(sum((T_sim1 - Y_train).^2) ./ M);
error2 = sqrt(sum((T_sim2 - Y_test ).^2) ./ N);
disp(['训练集数据的RMSE为：', num2str(error1)])
disp(['测试集数据的RMSE为：', num2str(error2)])

%  R2
R1 = 1 - norm(Y_train - T_sim1)^2 / norm(Y_train - mean(Y_train))^2;
R2 = 1 - norm(Y_test -  T_sim2)^2 / norm(Y_test -  mean(Y_test ))^2;
disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

%  MAE
mae1 = sum(abs(T_sim1 - Y_train)) ./ M ;
mae2 = sum(abs(T_sim2 - Y_test )) ./ N ;
disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

%  MBE
mbe1 = sum(T_sim1 - Y_train) ./ M ;
mbe2 = sum(T_sim2 - Y_test ) ./ N ;
disp(['训练集数据的MBE为：', num2str(mbe1)])
disp(['测试集数据的MBE为：', num2str(mbe2)])

% MSE
mse1 = sum((T_sim1 - Y_train).^2)./M;
mse2 = sum((T_sim2 - Y_test).^2)./N;
disp(['训练集数据的MSE为：', num2str(mse1)])
disp(['测试集数据的MSE为：', num2str(mse2)])

% MAPE
MAPE1 = mean(abs((Y_train-T_sim1)./Y_train));
MAPE2 = mean(abs((Y_test-T_sim2)./Y_test));
disp(['训练集数据的MAPE为：', num2str(MAPE1)])
disp(['测试集数据的MAPE为：', num2str(MAPE2)])

%%  绘图
figure
hold on;
x_axis1 = 1:M;
% 绘制置信区间阴影 (95% 置信区间)
fill([x_axis1, fliplr(x_axis1)], [T_int1(:,1)', fliplr(T_int1(:,2)')], ...
    [0.8, 0.8, 1], 'EdgeColor', 'none', 'FaceAlpha', 0.5); 
% 绘制真实值和预测值
plot(x_axis1, Y_train, 'b-*', 'LineWidth', 1);
plot(x_axis1, T_sim1, 'r-v', 'LineWidth', 1.5);

legend('95% 置信区间', '真实值', '预测值')
xlabel('预测样本')
ylabel('预测结果')
title({'训练集预测结果对比'; ['RMSE=' num2str(error1)]})
xlim([1, M])
grid on;
hold off;

figure
hold on;
x_axis2 = 1:N;
% 绘制置信区间阴影
fill([x_axis2, fliplr(x_axis2)], [T_int2(:,1)', fliplr(T_int2(:,2)')], ...
    [0.8, 0.8, 1], 'EdgeColor', 'none', 'FaceAlpha', 0.5); 
% 绘制真实值和预测值
plot(x_axis2, Y_test, 'b-*', 'LineWidth', 1);
plot(x_axis2, T_sim2, 'r-v', 'LineWidth', 1.5);

legend('95% 置信区间', '真实值', '预测值')
xlabel('预测样本')
ylabel('预测结果')
title({'测试集预测结果对比'; ['RMSE=' num2str(error2)]})
xlim([1, N])
grid on;
hold off;

%% 误差图
absolute_error_train = abs(T_sim1 - Y_train);
relative_error_train = abs((T_sim1 - Y_train) ./ Y_train);
absolute_error_test = abs(T_sim2 - Y_test);
relative_error_test = abs((T_sim2 - Y_test) ./ Y_test);

% 训练集
figure;
yyaxis left;
plot(1:M, absolute_error_train, 'b-*', 'LineWidth', 1.5);
ylabel('绝对误差');
xlabel('样本');
yyaxis right;
plot(1:M, relative_error_train, 'r--v', 'LineWidth', 1.5);
ylabel('相对误差');
legend('绝对误差', '相对误差');
title('训练集绝对误差和相对误差对比');
grid;

%测试集
figure;
yyaxis left;
plot(1:N, absolute_error_test, 'b-*', 'LineWidth', 1.5);
ylabel('绝对误差');
xlabel('样本');
yyaxis right;
plot(1:N, relative_error_test, 'r--v', 'LineWidth', 1.5);
ylabel('相对误差');
legend('绝对误差', '相对误差');
title('测试集绝对误差和相对误差对比');
grid;
