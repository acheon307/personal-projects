%%% ================================================================== %%%
%
% Project: L1 Stability 
% Author(s): Allison Cheon
% Last Revised: 11.3.2026
% File: L1 Fixed Point Mass Ratio"
% Purpose: This MATLAB script defines the nonlinear equilibrium equation 
% for the L1 Lagrange point. By using the fzero function, the Earth-Moon
% mass ratio can be found. The L1 is recalculated for about 200 
% hypothetical mass ratios. Plots are generated to visually show how the 
% equilibrium locations change based on the change in mass ratios.
% 
% AI Assistance:
% OpenAI ChatGPT was used to help with the development and debugging of
% this script.
%
%%% ================================================================== %%%
clear; clc; close all;

%% 
%%% Real Earth-Mass Ratio to set as baseline
mu_EM = 0.01215;

% Equilibrium equation on x-axis
% for L1 point, y=z=0 since it's a coliniear equilibrium point 
L1_equation = @(x,mu) x ...
    - (1-mu).*(x+mu)./abs(x+mu).^3 ...
    - mu.*(x-1+mu)./abs(x-1+mu).^3;
%% 
% Finding L1 for Earth-Moon system 
% Using Distance Units (DU) which is common for CR3BP. 
% 1 DU = 384,400 km
earth_x = -mu_EM;           % Earth's position in DU 
moon_x  = 1-mu_EM;          % Moon's position in DU
margin = 1e-8;              % margin so that we find L1 instead of L2/L3

% fzero finds the root of single-variable nonlinear equation.
x_L1_EM = fzero(@(x) L1_equation(x,mu_EM), ...
                [earth_x + margin, moon_x - margin]);

residual = L1_equation(x_L1_EM,mu_EM); % sanity check that it's about 0

% Display Results
fprintf('--- Actual Earth-Moon system ---\n');
fprintf('Mass ratio mu              = %.8f\n',mu_EM);
fprintf('Earth position (DU)        = %.8f\n',earth_x);
fprintf('Moon position (DU)         = %.8f\n',moon_x);
fprintf('L1 position (DU)           = %.8f\n',x_L1_EM);
fprintf('Distance L1 to Moon (DU)   = %.8f\n',moon_x-x_L1_EM);
fprintf('Fixed-point residual       = %.3e\n\n',residual);

% Results in about x_L1_EM = 0.8369, which matches the value obtained by 
% Hysa
% (https://www.researchgate.net/publication/382589008_NUMERICAL_STUDY_
% OF_THE_LINEAR_AND_NONLINEAR_DYNAMICS_NEAR_
% L1_AND_L2_IN_THE_EARTH-MOON_SYSTEM)

%% 
% Plots for showing the Earth, Moon, and L1 point on the x-axis
figure('Color','w','Name','Earth-Moon L1 Geometry');
hold on;

plot([earth_x moon_x],[0 0],'k--','LineWidth',1.2);

% Earth
plot(earth_x,0,'bo','MarkerSize',12,'MarkerFaceColor','b');

% Moon
plot(moon_x,0,'ko','MarkerSize',8,'MarkerFaceColor','k');

% L1 Point
plot(x_L1_EM,0,'ro','MarkerSize',9,'MarkerFaceColor','r');

% Labels
text(earth_x,0.035,'Earth','HorizontalAlignment','center');
text(moon_x,0.035,'Moon','HorizontalAlignment','center');
text(x_L1_EM,-0.04,'L1','HorizontalAlignment','center');

xlabel('Barycentric x-position (nondimensional DU)');
ylabel('Barycentric y-position (nondimensional DU)');
title('CR3BP: Earth-Moon L1 equilibrium point');

ylim([-0.10,0.10]); xlim([-0.12,1.10]);
yticks([]);

grid on; box on;
hold off;

%% 
% Sweep the mass ratio and recalculate the L1 fixed points.
% Basically changing mu from a moon with lighter mass to a much heavier
% mass. The Earth-Moon distance stays the same.

mu_values = linspace(0.001,0.20,200); % mu ranges from 0.001 to 0.20
x_L1_values = zeros(size(mu_values)); 
moon_distance_values = zeros(size(mu_values));

for k = 1:numel(mu_values)
    mu = mu_values(k);
    earth = -mu;
    moon = 1-mu;

    % recalculating L1 point
    x_L1_values(k) = fzero(@(x) L1_equation(x,mu), ...
                            [earth+margin, moon-margin]);

    % Distance to the moon 
    moon_distance_values(k) = moon - x_L1_values(k);
end

%% 
% Plots to show the new L1 locations and distances from moon vs. the mass 
% ratio.
figure('Color','w','Name','Mass Ratio Parameter Sweep');

subplot(2,1,1);
plot(mu_values,x_L1_values,'b-','LineWidth',2); hold on;
plot(mu_EM,x_L1_EM,'ro','MarkerFaceColor','r');

xlabel('Mass ratio \mu = m_{Moon}/(m_{Earth}+m_{Moon})');
ylabel('L1 barycentric x (DU)');

title('How L1 location changes with mass ratio');
legend('Hypothetical systems','Actual Earth-Moon','Location','best');
grid on; box on;

subplot(2,1,2);
plot(mu_values,moon_distance_values,'m-','LineWidth',2); hold on;
plot(mu_EM,moon_x-x_L1_EM,'ro','MarkerFaceColor','r');
xlabel('Mass ratio \mu');
ylabel('Moon-to-L1 distance (DU)');
title('How close L1 is to the Moon');
grid on; box on;

%% 
% Verify the swept solution residuals.
residual_values = arrayfun(@(mu,x) L1_equation(x,mu), ...
                           mu_values,x_L1_values);
fprintf('Maximum sweep residual: %.3e\n',max(abs(residual_values)));
