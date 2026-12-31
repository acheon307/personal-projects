%%% ================================================================== %%%
%
% Project: L1 Stability 
% Author(s): Allison Cheon
% Last Revised: 11.13.2026
% File: L1 Orbital Eccentricity and Periodic Movement
% Purpose: This MATLAB script studies how the Moon's orbital
% eccentricity changes the position of the Earth-Moon L1
% point over one lunar revolution. 
% fzero used to calculate normalized L1 location from the CR3BP 
% equilibrium equation.
% The Keplerian ellipse equation is used to scale Earth, Moon,
% and L1 coordinates by the varying Earth-Moon separation. 
% Various eccentricities are compared and a mass-ratio sweep
% shows how the Moon's relative mass affects the periodic motion.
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
e_EM = 0.0549;   % Approximate lunar orbital eccentricity
a_km = 384400;   % Approximate Earth-Moon semimajor axis (km)


% In rotating-pulsating (dimensionless) coordinates, Earth is at -mu
% and Moon is at 1-mu. Separated by 1 distance unit.
% The constant coordinate x_L1 is measured from the barycenter, toward
% the Moon, on the instantaneous Earth-Moon line.
L1_equation = @(x,mu) x ...
    - (1-mu).*(x+mu)./abs(x+mu).^3 ...
    - mu.*(x-1+mu)./abs(x-1+mu).^3;

% use margin to find L1, not L2 or L3.
x_L1_EM = fzero(@(x) L1_equation(x,mu_EM), ...
                [-mu_EM + margin, 1-mu_EM - margin]);

% Normalized distances from Earth and Moon to L1.
d_Earth_L1_DU = x_L1_EM + mu_EM;
d_Moon_L1_DU  = (1-mu_EM) - x_L1_EM;

fprintf('--- Earth-Moon L1 geometric baseline ---\n');
fprintf('Mass ratio mu                 = %.6f\n',mu_EM);
fprintf('Lunar eccentricity e         = %.4f\n',e_EM);
fprintf('Normalized L1 x-coordinate  = %.8f DU\n',x_L1_EM);
fprintf('Earth-to-L1 fraction of r   = %.8f\n',d_Earth_L1_DU);
fprintf('Moon-to-L1 fraction of r    = %.8f\n\n',d_Moon_L1_DU);

%% 
%%% Earth-Moon separation fro elliptical lunar orbit
% f is the true anomaly, measured in radians from periapsis.
% f = 0: perigee (Moon closest to Earth)
% f = pi: apogee (Moon farthest from Earth)
% f = 2*pi: completes one revolution

% The two-body Keplerian separation is:
% r(f) = a*(1-e^2)/(1+e*cos(f))
% For e = 0, r(f) = a, so the orbital separation is constant.

% plots show changes versus orbital phase, not an evenly timed animation.
f = linspace(0,2*pi,721);
f_deg = rad2deg(f);
e_values = [0, e_EM, 0.15, 0.30]; % Circular, real, hypothetical cases

% Each row corresponds to an eccentricity in e_values.
r_km = zeros(numel(e_values),numel(f));
x_L1_km = zeros(size(r_km));
d_Earth_L1_km = zeros(size(r_km));
d_Moon_L1_km = zeros(size(r_km));

for k = 1:numel(e_values)
    e = e_values(k);
    r_km(k,:) = a_km*(1-e^2)./(1+e*cos(f));

    % Multiply dimensionless, rotating-pulsating positions by r(f).
    x_L1_km(k,:) = x_L1_EM*r_km(k,:);
    d_Earth_L1_km(k,:) = d_Earth_L1_DU*r_km(k,:);
    d_Moon_L1_km(k,:)  = d_Moon_L1_DU*r_km(k,:);
end

%% 
%%% Visualization of separation and physical L1 position vs. orbital phase.
figure('Color','w','Name','Eccentricity: Separation and L1 Position');
tiledlayout(2,1,'TileSpacing','compact','Padding','compact');

nexttile;
hold on;
for k = 1:numel(e_values)
    plot(f_deg,r_km(k,:),'LineWidth',1.8, ...
        'DisplayName',sprintf('e = %.4f',e_values(k)));
end

xlabel('True anomaly f (degrees)');
ylabel('Earth-Moon separation (km)');
title('Elliptical lunar orbit: Earth-Moon separation');
xlim([0 360]);
legend('Location','best');
grid on; box on;
hold off;

nexttile;
hold on;
for k = 1:numel(e_values)
    plot(f_deg,x_L1_km(k,:),'LineWidth',1.8, ...
        'DisplayName',sprintf('e = %.4f',e_values(k)));
end

xlabel('True anomaly f (degrees)');
ylabel('L1 barycentric distance along Earth-Moon line (km)');
title('Physical L1 distance from the barycenter');
xlim([0 360]);
legend('Location','best');
grid on; box on;
hold off;

%%% L1 distacne to earth and moon for eccentricity 
k_EM = 2; % Row in e_values for e_EM
figure('Color','w','Name','Real Moon Eccentricity: L1 Distances');
plot(f_deg,d_Earth_L1_km(k_EM,:),'b-','LineWidth',2); 

hold on;
plot(f_deg,d_Moon_L1_km(k_EM,:),'m-','LineWidth',2);

xlabel('True anomaly f (degrees)');
ylabel('Distance to L1 (km)');
title(sprintf('Earth-L1 and Moon-L1 distances (e = %.4f)',e_EM));
legend('Earth to L1','Moon to L1','Location','best');
xlim([0 360]);
grid on; box on; hold off;

%%% 2D inertial geometry 
% Earth, Moon, and nominal L1 position all rotate w true anomaly.
% multiplying dimensional distance along E-M axis by [cos(f), sin(f)]
r_real = r_km(k_EM,:);
moon_X = (1-mu_EM)*r_real.*cos(f);
moon_Y = (1-mu_EM)*r_real.*sin(f);
earth_X = -mu_EM*r_real.*cos(f);
earth_Y = -mu_EM*r_real.*sin(f);
L1_X = x_L1_EM*r_real.*cos(f);
L1_Y = x_L1_EM*r_real.*sin(f);

figure('Color','w','Name','Inertial Earth Moon and L1 Curves');
plot(moon_X,moon_Y,'k-','LineWidth',1.8); hold on;
plot(L1_X,L1_Y,'r--','LineWidth',2);
plot(earth_X,earth_Y,'b-','LineWidth',1.8);
plot(0,0,'kx','MarkerSize',9,'LineWidth',1.5);
% Mark f = 0, point at which  Moon is closest to Earth.
plot(moon_X(1),moon_Y(1),'ko','MarkerFaceColor','k');
plot(L1_X(1),L1_Y(1),'ro','MarkerFaceColor','r');

xlabel('Barycentric inertial X-position (km)');
ylabel('Barycentric inertial Y-position (km)');
title('Elliptical Earth-Moon geometry and moving L1 location');
legend('Moon path','Instantaneous L1 path','Earth path','Barycenter', ...
    'Moon at perigee','L1 at perigee','Location','best');
axis equal; 
grid on; box on; hold off;

%%% Combined effect of mass-ratio and eccentricity changes 
% computes the total range of barycentric L1 radial distance in one 
% lunar revolution. 
% Keplerian ellipse: r_max-r_min = 2*a*e. x_L1 constant 
% radial excursion is: Delta_r_L1 = abs(x_L1(mu)) * (2*a*e).
% This is radial excursion, NOT trajectory instability.
mu_values = linspace(0.001,0.20,120);
e_sweep = linspace(0,0.30,100);
x_sweep = zeros(size(mu_values));

for k = 1:numel(mu_values)
    mu = mu_values(k);
    x_sweep(k) = fzero(@(x) L1_equation(x,mu), ...
        [-mu + margin,1-mu - margin]);
end

% Rows: e_sweep
% Columns: mu_values.
L1_excursion_km = (2*a_km*e_sweep(:))*abs(x_sweep(:).');
figure('Color','w','Name','L1 Radial Excursion: Mass and Eccentricity');
hold on;

% Convert radial excursion from km to thousands of km.
imagesc(mu_values,e_sweep,L1_excursion_km / 1000);
xlim([min(mu_values), max(mu_values)]);
ylim([min(e_sweep), max(e_sweep)]);
set(gca,'YDir','normal');
cb = colorbar;
cb.Label.String = 'Peak-to-peak radial variation (10^3 km)';

plot(mu_EM,e_EM,'wo','MarkerSize',9,'LineWidth',2);

text(mu_EM + 0.007,e_EM + 0.008,'Actual Earth-Moon', ...
    'Color','w','FontSize',10,'FontWeight','bold');

xlabel('Mass ratio \mu = m_{Moon}/(m_{Earth}+m_{Moon})');
ylabel('Orbital eccentricity e');
title('Peak-to-Peak L1 Barycentric Radial Variation');

grid on; box on; hold off;

%%
%%% Overview 
r_perigee = a_km*(1-e_EM);
r_apogee  = a_km*(1+e_EM);
L1_perigee = x_L1_EM*r_perigee;
L1_apogee  = x_L1_EM*r_apogee;

fprintf('--- Real lunar eccentricity: geometric L1 motion ---\n');
fprintf('Earth-Moon distance at perigee = %.1f km\n',r_perigee);
fprintf('Earth-Moon distance at apogee  = %.1f km\n',r_apogee);
fprintf('L1 barycentric radial distance at perigee = %.1f km\n',L1_perigee);
fprintf('L1 barycentric radial distance at apogee  = %.1f km\n',L1_apogee);
fprintf('Peak-to-peak L1 radial variation = %.1f km\n', ...
    L1_apogee-L1_perigee);
fprintf('\nNote: The L1 location remains fixed in normalized rotating-\n');
fprintf('pulsating coordinates for fixed mu. Physical distances vary\n');
fprintf('with orbital phase. This script does not assess stability.\n');