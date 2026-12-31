%%% ================================================================== %%%
%
% Project: L1 Stability 
% Author(s): Allison Cheon
% Last Revised: 11.13.2026
% File: Jacobian and Linear Stability Analysis of L1
% Purpose: This MATLAB script is to study the linear stabiliy of the L1
% Lagrange point in the Circular Restricted 3-Body Problem (CR3BP)
% The fzero function was used to find the root of the nonlinear equilibrium
% equation. 
% The Jacobian is evaluated at the fixed point.
% eig() is used to classify stable, unstable, and oscillatory directions.
% The Earth-Moon mass ratios are varied to show the affects of the moon's 
% relative mass on the instabiliy growth rate.
% 
% AI Assistance:
% OpenAI ChatGPT was used to help with the development and debugging of
% this script.
%
%%% ================================================================== %%%
clear; clc; close all;

%% 
%%% Defining Earth-Moon system 
mu_EM = 0.01215;
margin = 1e-8;
earth_x = -mu_EM;
moon_x = 1-mu_EM;

% L1 is equilibrium (y=z=0)
% acceleration and rotating-frame velocity is set to zero
% 0 = x - (1-mu)*(x+mu)/|x+mu|^3 - mu*(x-1+mu)/|x-1+mu|^3
L1_equation = @(x,mu) x ...
    - (1-mu).*(x+mu)./abs(x+mu).^3 ...
    - mu.*(x-1+mu)./abs(x-1+mu).^3;

% use margin to find L1, not L2 or L3.
x_L1_EM = fzero(@(x) L1_equation(x,mu_EM), ...
    [earth_x + margin, moon_x - margin]);

%%
%%% Derive Jacobian of the 6D CR3BP syste, 
% X = [x; y; z; vx; vy; vz]
% In the rotating frame, the equations are:
%   xdot  = vx
%   ydot  = vy
%   zdot  = vz
%   vxdot = 2*vy + Omega_x
%   vydot = -2*vx + Omega_y
%   vzdot = Omega_z

% Effective potential is:
% Omega = (x^2 + y^2)/2 + (1-mu)/r1 + mu/r2

% The Jacobian is: J = dF/dX
% At co linear equilibrium, only need Omega_xx, Omega_yy, and Omega_zz.

% At y=z=0:
% S = (1-mu)/r1^3 + mu/r2^3.
% Then Omega_xx = 1+2*S, Omega_yy = 1-S, Omega_zz = -S.

r1 = abs(x_L1_EM + mu_EM);          % Distance from L1 to Earth (DU)
r2 = abs(x_L1_EM - 1 + mu_EM);      % Distance from L1 to Moon (DU)
S = (1-mu_EM)/r1^3 + mu_EM/r2^3;
Omega_xx = 1 + 2*S;
Omega_yy = 1 - S;
Omega_zz = -S;

% Rows: derivatives of [x; y; z; vx; vy; vz].
% The +/-2 entries are the Coriolis terms from the rotating frame.
J_L1 = [0,0,0,1,0,0;
        0,0,0,0,1,0;
        0,0,0,0,0,1;
        Omega_xx,0,0,0,2,0;
        0,Omega_yy,0,-2,0,0;
        0,0,Omega_zz,0,0,0];

%%
%%% Calculate and classify eigenvalues.
% The local linearized system is delta_Xdot = J_L1*delta_X.
% postive real ->  perturbations grow exponentially
% negaqtive real ->  perturbations decay exponentially
% pure imaginary -> oscillatory linear modes

eigenvalues_EM = eig(J_L1);

tol = 1e-7;                       
n_unstable = sum(real(eigenvalues_EM) > tol);
n_stable = sum(real(eigenvalues_EM) < -tol);
n_center = sum(abs(real(eigenvalues_EM)) <= tol);

fprintf('--- Actual Earth-Moon L1 stability ---\n');
fprintf('Mass ratio mu                  = %.8f\n',mu_EM);
fprintf('L1 position (DU)               = %.8f\n',x_L1_EM);
fprintf('Equilibrium equation residual  = %.3e\n', ...
    L1_equation(x_L1_EM,mu_EM));
fprintf('Jacobian at L1:\n');
disp(J_L1);
fprintf('Eigenvalues at L1 (1/nondimensional time unit):\n');
disp(eigenvalues_EM);
fprintf('Stable directions:   %d\n',n_stable);
fprintf('Unstable directions: %d\n',n_unstable);
fprintf('Center directions:   %d\n',n_center);

if n_unstable > 0
    fprintf('Classification: UNSTABLE (positive real eigenvalue).\n\n');
else
    fprintf('No positive real eigenvalue found; further analysis may be needed.\n\n');
end

%% 
%%% Plots for visualization.
figure('Color','w','Name','L1 Eigenvalues');
hold on;

% Plot eigenvalues
plot(real(eigenvalues_EM),imag(eigenvalues_EM), ...
    'bo','MarkerSize',9,'MarkerFaceColor','b');

% Label each eigenvalue on the graph
for k = 1:length(eigenvalues_EM)
    lambda = eigenvalues_EM(k);
    label = sprintf('%.3f %+.3fi', ...
                    real(lambda),imag(lambda));
    % Display the label next to its eigenvalue
    text(real(lambda)+0.12,imag(lambda)+0.08, ...
         label,'FontSize',10);
end

xline(0,'k--');
yline(0,'k--');

xlabel('Real Part of Eigenvalue');
ylabel('Imaginary Part of Eigenvalue');
title('Eigenvalues of the Jacobian at L1');

grid on;
box on;
hold off;

%%
%%% Repeating the Jacobian analysis for different mass ratios
mu_values = linspace(0.001,0.20,200);
x_L1_values = zeros(size(mu_values));
max_real_eig = zeros(size(mu_values));
frequency_1 = zeros(size(mu_values));
frequency_2 = zeros(size(mu_values));

for k = 1:numel(mu_values)
    mu = mu_values(k);
    earth = -mu;
    moon = 1-mu;

    % Calculate the L1 location for the current mass ratio
    x_L1 = fzero(@(x) L1_equation(x,mu), ...
        [earth + margin, moon - margin]);
    x_L1_values(k) = x_L1;

    % Recalculate the effective-potential second derivatives at L1
    r1 = abs(x_L1 + mu);
    r2 = abs(x_L1 - 1 + mu);
    S = (1-mu)/r1^3 + mu/r2^3;
    Oxx = 1 + 2*S;
    Oyy = 1 - S;
    Ozz = -S;

    % Jacobian matrix
    J = [0,0,0,1,0,0;
        0,0,0,0,1,0;
        0,0,0,0,0,1;
        Oxx,0,0,0,2,0;
        0,Oyy,0,-2,0,0;
        0,0,Ozz,0,0,0];

    lambda = eig(J);
    max_real_eig(k) = max(real(lambda));

    % Two oscillatory modes have positive imaginary frequencies
    % Sort them so the frequency curves do not swap between iterations
    frequencies = sort(imag(lambda(imag(lambda) > tol)));
    if numel(frequencies) == 2
        frequency_1(k) = frequencies(1);
        frequency_2(k) = frequencies(2);
    else

        frequency_1(k) = NaN;
        frequency_2(k) = NaN;
        warning('Expected two oscillatory frequencies at mu = %.5f.',mu);
    end
end

%% 
%%% Visualizations for the step above.
figure('Color','w','Name','L1 Stability versus Mass Ratio');

subplot(2,1,1);
plot(mu_values,max_real_eig,'b-','LineWidth',2); hold on;
plot(mu_EM,max(real(eigenvalues_EM)),'ro', ...
    'MarkerFaceColor','r','MarkerSize',7);
yline(0,'k--');
xlabel('Mass ratio \mu = m_{Moon}/(m_{Earth}+m_{Moon})');
ylabel('Maximum real eigenvalue (1/TU)');
title('L1 Instability Growth Rate versus Mass Ratio');
legend('Hypothetical systems','Actual Earth-Moon','Zero growth', ...
    'Location','best');
grid on; box on;
hold off;

subplot(2,1,2);
plot(mu_values,frequency_1,'m-','LineWidth',2); hold on;
plot(mu_values,frequency_2,'g-','LineWidth',2);
% Baseline is plotted at the positive imaginary parts of its eigenvalues.
freq_EM = sort(imag(eigenvalues_EM(imag(eigenvalues_EM)>tol)));
plot(mu_EM,freq_EM(1),'ro','MarkerFaceColor','r','MarkerSize',7);
plot(mu_EM,freq_EM(2),'ro','MarkerFaceColor','r','MarkerSize',7);
xlabel('Mass ratio \mu');
ylabel('Oscillation frequency (rad/TU)');
title('L1 Linear Oscillation Frequencies versus Mass Ratio');
legend('Lower-frequency mode','Higher-frequency mode','Actual Earth-Moon', ...
    'Location','best');
grid on; box on;
hold off;

%% 
%%% Overview of variations in mass-ratio.
fprintf('--- Mass-ratio sweep overview ---\n');
fprintf('Mass ratio range: %.3f to %.3f\n',mu_values(1),mu_values(end));
fprintf('Minimum max(real(eig(J))) = %.6f\n',min(max_real_eig));
fprintf('Maximum max(real(eig(J))) = %.6f\n',max(max_real_eig));
if all(max_real_eig > tol)
    fprintf('L1 remains linearly unstable throughout the tested range.\n');
else
    fprintf('Check the mass ratios with nonpositive maximum real part.\n');
end
