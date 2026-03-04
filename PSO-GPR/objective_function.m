function [rmse, r2] = objective_function(X_train, Y_train, params)
    gprMdl = fitrgp(X_train, Y_train, 'KernelFunction', 'squaredexponential', 'KernelParameters', [params(1);params(2)], 'Standardize', true);
    T_sim = predict(gprMdl, X_train);
    rmse = sqrt(mean((T_sim - Y_train).^2));
    r2 = 1 - sum((Y_train - T_sim).^2) / sum((Y_train - mean(Y_train)).^2);
end
