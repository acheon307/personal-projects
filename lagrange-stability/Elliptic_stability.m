%%% ================================================================== %%%
%
% Project: L1 Stability 
% Author(s): Allison Cheon
% Last Revised: 11.13.2026 
% File: L1 Elliptic Stability and 3D Spacecraft Dynamics
% Purpose: This MATLAB script studies how lunar orbital eccentricity
% and mass ratio affect stability near the Earth-Moon L1 point in the
% spatial (3D) Elliptic Restricted Three-Body Problem (ER3BP).
% The L1 reference point is calculated using fzero. 
% The six-dimensional nonlinear equations are linearized to obtain 
% a periodic 6-by-6 Jacobian. 
% ode45 integrates the state-transition matrix over one
% revolution
% Floquet multipliers measure linear instability.
% A parameter sweep compares stability for different mass ratios
% and eccentricities. Nonlinear 3D spacecraft trajectories show
% how small departures from L1 evolve, using clear local 3D plots,
% full-revolution orbital paths, and distance vs. phase plots.
%
% Main reference: Celletti, Lhotka, and Pucacco (2024), Physica D,
% Eqs. (2.1)-(2.3). 
%
% Ignores things like solar gravity, lunar inclination, 
% other perturbations, and spacecraft thrust. The 3D
% trajectories below are not corrected periodic halo orbits.
% 
% AI Assistance:
% OpenAI ChatGPT was used to help with the development and debugging of
% this script.
%
%%% ================================================================== %%%
clear; clc; close all;

%%
%%% Earth-Moon parameters and the L1 reference point
mu_EM = 0.01215; % Moon mass/(Earth + Moon mass)
e_EM = 0.0549; % approx lunar orbital eccentricity
a_km = 384400; % approx Earth-Moon semimajor axis (km)
margin = 1e-8; 

% In dimensionless rotating-pulsating coordinates:
% Earth = (-mu,0,0), Moon = (1-mu,0,0)
% L1 between the primaries at (x_L1,0,0)
% all rotating-frame velocities and accelerations to zero
% gives this equilibrium equation along the x axis.
L1_equation = @(x,mu) x ...
    - (1-mu).*(x+mu)./abs(x+mu).^3 ...
    - mu.*(x-1+mu)./abs(x-1+mu).^3;

x_L1_EM = fzero(@(x) L1_equation(x,mu_EM), ...
    [-mu_EM+margin, 1-mu_EM-margin]);

% State is X = [x;y;z;x';y';z'].
X_L1 = [x_L1_EM; 0; 0; 0; 0; 0];

fprintf('--- Earth-Moon L1 baseline ---\n');
fprintf('Mass ratio mu                 = %.6f\n',mu_EM);
fprintf('Orbital eccentricity e       = %.4f\n',e_EM);
fprintf('L1 normalized position (DU)  = %.8f\n',x_L1_EM);
fprintf('Fixed-point residual         = %.3e\n\n', ...
    L1_equation(x_L1_EM,mu_EM));

%%
%%% Spatial ER3BP and the Jacobian at L1
% The spatial rotating-pulsating equations (Celletti et al., 2024) are:
% x''-2*y'=q(f)*U_x
% y''+2*x=q(f)*U_y
% z''+z=q(f)*U_z
%
% where q(f)=1/(1+e*cos(f)) and
% U=0.5*(x^2+y^2+z^2)+(1-mu)/r1+mu/r2.
%
% At L1, all first derivatives of U to go 0.
% X_L1 is a fixed ref solution in rotating-pulsating coordinates. 
% Its physical position moves periodically because Earth-Moon 
% separation varies.
%
% The perturbation equation is deltaX'=J(f)*delta
% J(f) is a periodic 6x6 Jacobian
% At e=0, J is constant
J_circular = spatial_J(0,mu_EM,0,x_L1_EM);
lambda_circular = eig(J_circular);

fprintf('--- Circular (e=0) 3D Jacobian check ---\n');
fprintf('Jacobian at L1:\n');
disp(J_circular);
fprintf('Six eigenvalues (per radian of true anomaly):\n');
disp(lambda_circular);
fprintf('Expected: real +/- pair and TWO imaginary +/- pairs.\n\n');

% Check the full nonlinear right-hand side at L1. (Ideally zero)
reference_residual = norm(spatial_ER3BP(0,X_L1,mu_EM,e_EM));
fprintf('ER3BP reference residual at f=0: %.3e\n\n', ...
    reference_residual);

%%
%%% Floquet stability of L1 over one complete lunar revolution
% Linear disturbances satisfy deltaX' = J(f)*deltaX.
% The state-transition matrix Phi solves:
% Phi'=J(f)*Phi
% Phi(0) = I_6.
% full cycle: M = Phi(2*pi) is the monodromy matrix.
% Its eigenvalues are floquent multipliers.
% If any |multiplier| > 1, perturbations grow over a full cycle.

options = odeset('RelTol',1e-10,'AbsTol',1e-12);
M_EM = monodromy_3D(mu_EM,e_EM,x_L1_EM,options);
multipliers_EM = eig(M_EM);
rho_EM = max(abs(multipliers_EM));
growth_EM = log(rho_EM)/(2*pi); % Growth exponent per radian of f

fprintf('--- Actual Earth-Moon spatial Floquet analysis ---\n');
fprintf('Floquet multipliers:\n');
disp(multipliers_EM);
fprintf('Largest multiplier magnitude  = %.6e\n',rho_EM);
fprintf('Growth exponent per radian    = %.6f\n',growth_EM);
if rho_EM > 1+1e-6
    fprintf('Classification: LINEARLY UNSTABLE over one lunar orbit.\n\n');
else
    fprintf('No unstable multiplier resolved; inspect numerics.\n\n');
end

% sanity check: e=0 makes J constant, so Phi(2*pi) = expm(2*pi*J).
M_circular = monodromy_3D(mu_EM,0,x_L1_EM,options);
M_exact = expm(2*pi*J_circular);
relative_error = norm(M_circular-M_exact,'fro')/norm(M_exact,'fro');
fprintf('Circular-model monodromy relative error = %.3e\n\n', ...
    relative_error);

%%
%%% Visualization of floquet multipliers in the spatial model
% logarithmic y-axis for easier to comparison to stability threshold 
% |m|=1.
figure('Color','w','Name','Figure 1: 3D Floquet Multipliers');
multiplier_magnitudes = sort(abs(multipliers_EM),'descend');
semilogy(1:6,max(multiplier_magnitudes,eps),'bo-', ...
    'LineWidth',1.5,'MarkerSize',8,'MarkerFaceColor','b');
hold on;
yline(1,'k--','Stability threshold |m| = 1','LineWidth',1.1);
xlabel('Floquet multiplier index (sorted by magnitude)');
ylabel('Floquet multiplier magnitude |m|');
title(sprintf('Spatial L1 Floquet Multipliers (e = %.4f)',e_EM));
xticks(1:6);
grid on; box on; hold off;

%%
%%% Visualization of instability growth rate vs. orbital eccentricity
% The Moon mass ratio is held at the actual value.
e_values = linspace(0,0.30,31);
growth_values = zeros(size(e_values));

for k = 1:numel(e_values)
    M = monodromy_3D(mu_EM,e_values(k),x_L1_EM,options);
    growth_values(k) = log(max(abs(eig(M))))/(2*pi);
end

figure('Color','w','Name','Figure 2: 3D Floquet Growth');
plot(e_values,growth_values,'b-','LineWidth',2); hold on;
plot(e_EM,growth_EM,'ro','MarkerSize',8,'MarkerFaceColor','r');
xlabel('Orbital eccentricity e');
ylabel('Growth exponent per radian of true anomaly');
title('Spatial L1 Linear Instability versus Eccentricity');
legend('Hypothetical eccentricities','Actual Earth-Moon', ...
    'Location','best');
grid on; box on; hold off;

%%
%%% Visualization to compare spatial linear and nonlinear perturbations
% start with small 3D displacement so linearization is valid
% over a short interval. All six state components are compared.
% A combined state norm mixes normalized positions and derivatives;
small_delta = [1e-7; 0; 2e-7; 0; 0; 0];
f_short = linspace(0,2,250);
compare_e = [0,e_EM,0.15];

figure('Color','w','Name','Figure 3: 3D Linear versus Nonlinear');
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

nexttile; hold on;
for k = 1:numel(compare_e)
    e = compare_e(k);
    [f_lin,D_lin] = ode45(@(f,d) ...
        spatial_J(f,mu_EM,e,x_L1_EM)*d, ...
        f_short,small_delta,options);
    semilogy(f_lin,vecnorm(D_lin,2,2),'LineWidth',1.8, ...
        'DisplayName',sprintf('e = %.4f',e));
end
xlabel('True anomaly f (radians)');
ylabel('Linear state perturbation norm');
title('Linearized 6D model');
legend('Location','northwest'); grid on; box on; hold off;

nexttile; hold on;
for k = 1:numel(compare_e)
    e = compare_e(k);
    [f_nonlin,X_nonlin] = ode45(@(f,X) ...
        spatial_ER3BP(f,X,mu_EM,e), ...
        f_short,X_L1+small_delta,options);
    delta_nonlin = X_nonlin-X_L1.';
    semilogy(f_nonlin,vecnorm(delta_nonlin,2,2), ...
        'LineWidth',1.8,'DisplayName',sprintf('e = %.4f',e));
end
xlabel('True anomaly f (radians)');
ylabel('Nonlinear state deviation norm');
title('Full nonlinear 6D model');
legend('Location','northwest'); grid on; box on; hold off;

%%
%%% Visualization of mass-ratio and eccentricity stability heat map
% each grid point requires a 6x6 state-transition integration over 2*pi.
mu_values = linspace(0.001,0.20,18);
e_sweep = linspace(0,0.30,16);
growth_map = zeros(numel(e_sweep),numel(mu_values));
sweep_options = odeset('RelTol',1e-8,'AbsTol',1e-10);

for i = 1:numel(mu_values)
    mu = mu_values(i);
    x_L1 = fzero(@(x) L1_equation(x,mu), ...
        [-mu+margin,1-mu-margin]);
    for j = 1:numel(e_sweep)
        e = e_sweep(j);
        M = monodromy_3D(mu,e,x_L1,sweep_options);
        growth_map(j,i) = log(max(abs(eig(M))))/(2*pi);
    end
end

figure('Color','w','Name','Figure 4: 3D Instability Heat Map');
imagesc(mu_values,e_sweep,growth_map);
set(gca,'YDir','normal'); hold on;
plot(mu_EM,e_EM,'wo','MarkerSize',9,'LineWidth',2);
text(mu_EM+0.008,e_EM+0.009,'Actual Earth-Moon', ...
    'Color','w','FontWeight','bold','FontSize',10);
xlim([min(mu_values),max(mu_values)]);
ylim([min(e_sweep),max(e_sweep)]);
cb = colorbar;
cb.Label.String = 'Floquet growth exponent (per radian of true anomaly)';
xlabel('Mass ratio \mu = m_{Moon}/(m_{Earth}+m_{Moon})');
ylabel('Orbital eccentricity e');
title('Spatial L1 Instability: Mass Ratio and Eccentricity');
grid on; box on; hold off;

%%
%%% Visualization of full-revolution nonlinear spacecraft trajectories
% The same initial normalized state is used for all three eccentricities.
%
% Small displacement (DU) and velocity (DU / radian of true anomaly).
% The vertical displacement and vertical velocity generate genuine 3D
% motion. L1 is at X_L1 in rotating-pulsating coordinates.
trajectory_delta = [1e-5; 0; 4e-4; 0; 6e-4; 0];
X_initial = X_L1 + trajectory_delta;
compare_traj_e = [0,e_EM,0.15];
traj_colors = lines(numel(compare_traj_e));

% mesh and small internal solver step 
f_traj = linspace(0,2*pi,1600);
trajectory_data = cell(size(compare_traj_e));

% Stop integration at a close approach to either primary
earth_radius_km = 6378;
moon_radius_km = 1737;
safety_factor = 1.5;

for k = 1:numel(compare_traj_e)
    e = compare_traj_e(k);
    trajectory_options = odeset(options,'MaxStep',0.02, ...
        'Events',@(f,X) primary_approach(f,X,mu_EM,e,a_km, ...
            earth_radius_km,moon_radius_km,safety_factor));

    [f_out,X_out,f_event,~,event_index] = ode45( ...
        @(f,X) spatial_ER3BP(f,X,mu_EM,e), ...
        f_traj,X_initial,trajectory_options);

    % Store the solver time samples together with each trajectory
    % If an event occurs, f_out ends before 2*pi endpoint.
    trajectory_data{k} = struct('f',f_out,'X',X_out, ...
        'event_f',f_event,'event_id',event_index,'e',e);

    % 3D distance from physical L1 reference.
    sep_km = a_km*(1-e^2)./(1+e*cos(f_out));
    relative_xyz = X_out(:,1:3)-[x_L1_EM,0,0];
    trajectory_data{k}.relative_km = relative_xyz.*sep_km;
    trajectory_data{k}.distance_km = sqrt(sum( ...
        trajectory_data{k}.relative_km.^2,2));

    fprintf('--- Trajectory e=%.4f ---\n',e);
    fprintf('Last integrated true anomaly = %.3f deg\n',rad2deg(f_out(end)));
    fprintf('Initial displacement from L1 = %.2f km\n', ...
        trajectory_data{k}.distance_km(1));
    fprintf('Final displacement from L1   = %.2f km\n', ...
        trajectory_data{k}.distance_km(end));
    if ~isempty(f_event)
        fprintf('Stopped early: close approach to a primary.\n');
    else
        fprintf('Completed one full revolution.\n');
    end
end

%%
%%% Visualization of local 3D view near L1
%
% shows the spacecraft's physical displacement relative to the
% moving L1 reference in kilometers
local_end = 1.2;
figure('Color','w','Name','Figure 5: Local 3D Motion Relative to L1', ...
    'Position',[80 100 1440 510]);
tiledlayout(1,3,'TileSpacing','compact','Padding','compact');
for k = 1:numel(compare_traj_e)
    data = trajectory_data{k};
    indices = data.f <= local_end;
    P = data.relative_km(indices,:);

    nexttile;
    plot3(P(:,1),P(:,2),P(:,3),'-', ...
        'Color',traj_colors(k,:),'LineWidth',2.0);
    hold on;
    plot3(0,0,0,'ro','MarkerFaceColor','r','MarkerSize',7); % L1
    plot3(P(1,1),P(1,2),P(1,3),'ks','MarkerFaceColor','k', ...
        'MarkerSize',6); % Start
    plot3(P(end,1),P(end,2),P(end,3),'o', ...
        'Color',traj_colors(k,:),'MarkerFaceColor',traj_colors(k,:), ...
        'MarkerSize',6); % End of local window
    xlabel('East-West from L1 (km)');
    ylabel('Cross-track from L1 (km)');
    zlabel('Out-of-plane from L1 (km)');
    title(sprintf('e = %.4f | first %.1f rad',data.e,local_end));
    axis equal;
    grid on; box on;
    view(40,25);
    hold off;
end
sgtitle('Local 3D spacecraft motion relative to instantaneous L1');

%%
%%% Visualization of full lunar revolution
% rotating-frame x-y projections
% A 2D top-down view 
figure('Color','w','Name','Figure 6: Full-Revolution XY Trajectories', ...
    'Position',[80 100 1440 525]);
tiledlayout(1,3,'TileSpacing','compact','Padding','compact');
for k = 1:numel(compare_traj_e)
    data = trajectory_data{k};
    X = data.X;
    nexttile;
    plot(X(:,1),X(:,2),'-','Color',traj_colors(k,:), ...
        'LineWidth',1.7);
    hold on;
    plot(-mu_EM,0,'bo','MarkerFaceColor','b','MarkerSize',7);
    plot(1-mu_EM,0,'ko','MarkerFaceColor','k','MarkerSize',7);
    plot(x_L1_EM,0,'ro','MarkerFaceColor','r','MarkerSize',7);
    plot(X(1,1),X(1,2),'ks','MarkerFaceColor','k','MarkerSize',6);
    plot(X(end,1),X(end,2),'d','Color',traj_colors(k,:), ...
        'MarkerFaceColor',traj_colors(k,:),'MarkerSize',7);
    xlabel('x (normalized DU)');
    ylabel('y (normalized DU)');
    if isempty(data.event_f)
        title(sprintf('e = %.4f | full 360 deg',data.e));
    else
        title(sprintf('e = %.4f | stopped at %.1f deg', ...
            data.e,rad2deg(data.f(end))));
    end
    axis equal;
    grid on; box on;
    hold off;
end
sgtitle('Free spacecraft trajectories during one lunar revolution');
% Red circle=L1, blue=Earth, black circle=Moon;
% black square=start, colored diamond=final integrated position.

%%
%%% Visualization of departure from moving L1 (kilometers)
% comparing eccentricities and shows physical magnitude of 
% the displacement.
figure('Color','w','Name','Figure 7: Distance from L1 vs Orbital Phase', ...
    'Position',[160 150 1000 570]);
hold on;
for k = 1:numel(compare_traj_e)
    data = trajectory_data{k};
    semilogy(rad2deg(data.f),max(data.distance_km,eps),'-', ...
        'Color',traj_colors(k,:),'LineWidth',2.0, ...
        'DisplayName',sprintf('e = %.4f',data.e));
    plot(rad2deg(data.f(end)),data.distance_km(end),'o', ...
        'Color',traj_colors(k,:),'MarkerFaceColor',traj_colors(k,:), ...
        'MarkerSize',6,'HandleVisibility','off');
end
xlabel('True anomaly f (degrees)');
ylabel('Physical distance from instantaneous L1 (km)');
title('Spacecraft departure from L1 over one lunar revolution');
legend('Location','northwest');
xlim([0 360]);
grid on; box on;
hold off;

%%
%%% Visualization of inertial 3D geometry for the actual Earth-Moon case
% coordinates converted into inertial kilometers
% rotate through f
% multiply by instantaneous separation r(f)
data = trajectory_data{2};  % Actual e=0.0549
f_actual = data.f;
X_actual = data.X;
sep_actual = a_km*(1-e_EM^2)./(1+e_EM*cos(f_actual));

x = X_actual(:,1); y = X_actual(:,2); z = X_actual(:,3);
sat_X = sep_actual.*(x.*cos(f_actual)-y.*sin(f_actual));
sat_Y = sep_actual.*(x.*sin(f_actual)+y.*cos(f_actual));
sat_Z = sep_actual.*z;

% Use a full 0..2*pi reference orbit even if the spacecraft was stopped.
f_ref = linspace(0,2*pi,1400).';
r_ref = a_km*(1-e_EM^2)./(1+e_EM*cos(f_ref));
moon_X = (1-mu_EM)*r_ref.*cos(f_ref);
moon_Y = (1-mu_EM)*r_ref.*sin(f_ref);
earth_X = -mu_EM*r_ref.*cos(f_ref);
earth_Y = -mu_EM*r_ref.*sin(f_ref);
L1_X = x_L1_EM*r_ref.*cos(f_ref);
L1_Y = x_L1_EM*r_ref.*sin(f_ref);

figure('Color','w','Name','Figure 8: Inertial Earth-Moon Geometry', ...
    'Position',[100 90 1160 700]);
hold on;
plot3(moon_X,moon_Y,zeros(size(moon_X)),'k-', ...
    'LineWidth',1.3,'DisplayName','Moon orbit');
plot3(earth_X,earth_Y,zeros(size(earth_X)),'b-', ...
    'LineWidth',1.5,'DisplayName','Earth orbit');
plot3(L1_X,L1_Y,zeros(size(L1_X)),'r--', ...
    'LineWidth',1.7,'DisplayName','Moving L1 reference');
plot3(sat_X,sat_Y,sat_Z,'Color',[0.55 0.22 0.70], ...
    'LineWidth',2.0,'DisplayName','Uncontrolled spacecraft');
plot3(sat_X(1),sat_Y(1),sat_Z(1),'ks','MarkerFaceColor','k', ...
    'MarkerSize',7,'DisplayName','Spacecraft start');
plot3(sat_X(end),sat_Y(end),sat_Z(end),'md','MarkerFaceColor','m', ...
    'MarkerSize',7,'DisplayName','Spacecraft end');
plot3(0,0,0,'kx','LineWidth',1.4,'MarkerSize',9, ...
    'DisplayName','Barycenter');
xlabel('Inertial X (km)');
ylabel('Inertial Y (km)');
zlabel('Inertial Z (km)');
title('One-revolution Earth-Moon geometry and uncorrected spacecraft path');
legend('Location','eastoutside');
axis equal; view(30,25); grid on; box on;
rotate3d on;
hold off;

%%
%%% Visualization of out of plane spacecraft displacement
figure('Color','w','Name','Figure 9: Vertical Motion Comparison', ...
    'Position',[140 120 1000 490]);
hold on;
for k = 1:numel(compare_traj_e)
    data = trajectory_data{k};
    plot(rad2deg(data.f),data.relative_km(:,3), ...
        'Color',traj_colors(k,:),'LineWidth',1.8, ...
        'DisplayName',sprintf('e = %.4f',data.e));
end
xlabel('True anomaly f (degrees)');
ylabel('Displacement above/below orbital plane (km)');
title('Out-of-plane spacecraft motion over one lunar revolution');
legend('Location','best'); xlim([0 360]);
grid on; box on; hold off;

%%
%%% Overview of results
fprintf('--- Spatial ER3BP overview ---\n');
fprintf('Maximum Floquet growth, actual Earth-Moon: %.6f per radian\n', ...
    growth_EM);
fprintf('Lowest growth exponent in sweep:           %.6f\n', ...
    min(growth_map(:)));
fprintf('Highest growth exponent in sweep:          %.6f\n', ...
    max(growth_map(:)));
if all(growth_map(:) > 0)
    fprintf('All evaluated parameter combinations are linearly unstable.\n');
end
fprintf(['These are uncontolled trajectories, not closed halo orbits.\n']);

%%% ================================================================== %%%
% functions 

% 6x6 Jacobian of spatial ER3BP at the rotating-pulsating L1.
function J = spatial_J(f,mu,e,x_L1)
    r1 = abs(x_L1+mu);
    r2 = abs(x_L1-1+mu);
    S = (1-mu)/r1^3 + mu/r2^3;
    q = 1/(1+e*cos(f));

    J = [0, 0, 0, 1, 0, 0;
         0, 0, 0, 0, 1, 0;
         0, 0, 0, 0, 0, 1;
         q*(1+2*S), 0, 0, 0, 2, 0;
         0, q*(1-S), 0, -2, 0, 0;
         0, 0, -1+q*(1-S), 0, 0, 0];
end

% Nonlinear spatial ER3BP in rotating-pulsating coordinates.
% State: [x;y;z;x';y';z']
function dX = spatial_ER3BP(f,X,mu,e)
    x = X(1); y = X(2); z = X(3);
    vx = X(4); vy = X(5); vz = X(6);
    r1 = sqrt((x+mu)^2+y^2+z^2);
    r2 = sqrt((x-1+mu)^2+y^2+z^2);
    q = 1/(1+e*cos(f));

    Ux = x-(1-mu)*(x+mu)/r1^3-mu*(x-1+mu)/r2^3;
    Uy = y-(1-mu)*y/r1^3-mu*y/r2^3;
    Uz = z-(1-mu)*z/r1^3-mu*z/r2^3;

    dX = [vx;
          vy;
          vz;
          2*vy+q*Ux;
          -2*vx+q*Uy;
          -z+q*Uz];
end

% Integrate Phi'=J(f)*Phi
% Phi(0)=I6, from f=0 to 2*pi.
function M = monodromy_3D(mu,e,x_L1,options)
    phi_initial = eye(6);
    [~,Phi_flat] = ode45( ...
        @(f,p) variational_rhs_3D(f,p,mu,e,x_L1), ...
        [0,2*pi],phi_initial(:),options);
    M = reshape(Phi_flat(end,:).',6,6);
end

% State-transition matrix for 3D stability
% Phi'=J(f)*Phi
function dphi = variational_rhs_3D(f,phi_flat,mu,e,x_L1)
    Phi = reshape(phi_flat,6,6);
    dPhi = spatial_J(f,mu,e,x_L1)*Phi;
    dphi = dPhi(:);
end

% spacecraft remain outside a safety zone of each primary
% Convert to physical distance (km).
function [value,isterminal,direction] = primary_approach( ...
    f,X,mu,e,a_km,earth_radius_km,moon_radius_km,safety_factor)

    separation = a_km*(1-e^2)/(1+e*cos(f));
    r1_km = norm(X(1:3)-[-mu;0;0])*separation;
    r2_km = norm(X(1:3)-[1-mu;0;0])*separation;
    value = [r1_km-safety_factor*earth_radius_km;
             r2_km-safety_factor*moon_radius_km];
    isterminal = [1;1];
    direction = [-1;-1];
end
