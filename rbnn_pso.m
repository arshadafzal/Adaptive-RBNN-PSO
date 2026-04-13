function stats = rbnn_pso(X,Y,gamma,tol,pop,Maxiter)

%{
File:        rbnn_pso.m
Author:      Arshad Afzal
Date:        02-Feb-2026

Description:
Trains a Radial Basis Neural Network (RBNN) using Particle Swarm Optimization (PSO)

Inputs:
   X       - Normalized Input feature matrix (Nxd)using min–max normalization
   Y       - Target outputs (Nx1)
   gamma   - Spread parameter (controls width)
   tol     - Error tolerance for stopping criterion
   pop     - Population size (number of particles in PSO)
   Maxiter - Maximum number of PSO iterations

Outputs:
   stats   - Trained PSO–RBNN model structure

Reference:
Arshad Afzal,An Adaptive Scheme for Neuron Center Selection to Design...
 an Efficient Radial Basis Neural Network Using PSO...
 Mathematics, 14, 469, 2026. 
%}

% Parameters of PSO
[m, n] = size(X);
global phi
phi = zeros(m,m);
LB = zeros(1,n) ; UB = ones(1, n);
w = 1.5;               % Intertia Coefficient
c1 = 2.0;              % Personal Acceleration Coefficient
c2 = 2.0;              % Social Acceleration Coefficient
MaxVelocity = 0.2*(UB-LB);
MinVelocity = -MaxVelocity;

%% Network initialization
C = zeros(m,n);
MSE = zeros(size(X,1),1);
ShowIterInfo = true;   % Flag for Showing Iteration Informatin
for i = 1:m
        phi (i,1) = rbf(X(i,:),mean(X),gamma);
end
avg = mean(X);
for s = 1:n
     C(1,s) = avg(1,s);
end
MSE(1) = mse_pso(X,Y,gamma,1,C(1,:));

%% OUTER LOOP
for n_idx = 2:m
    %% Initialization
                      
    % Generate random centers
    parpos = rand(pop,n);

    % Generate random velocities
    parvel = rand(pop,n);

    % Compute Mean Squared Error (MSE)
    parcost = zeros(pop,1);
    for i = 1:pop
        parcost(i,:) = mse_pso(X,Y,gamma,n_idx,parpos(i,:));
    end
    % Personal Best
    pbestpos = parpos;
    pbestcost = parcost;

    % Initialize global best position and cost
    [gbest_cost,I] = min(pbestcost); 
    gbestpos = pbestpos(I,:);

    Bestcost = zeros(Maxiter, 1);Bestcost(1) = gbest_cost;
    Avgcost = zeros(Maxiter,1);

%% PSO LOOP
    for it=1:Maxiter
           for i=1:pop
               % Update Velocity
               parvel (i,:) = w*parvel(i,:) ...
                  + c1*rand(1,n).*(pbestpos(i,:) - parpos(i,:)) ...
                  + c2*rand(1,n).*(gbestpos - parpos(i,:));
                % Apply Velocity Limits
                parvel(i,:) = max(parvel(i,:), MinVelocity);
                parvel(i,:) = min(parvel(i,:), MaxVelocity);
                % Update Position
                parpos(i,:) = parpos(i,:) + parvel(i,:);
                % Apply Limits
                parpos(i,:) = max(parpos(i,:),0);
                parpos(i,:) = min(parpos(i,:),1);
                % Function Evaluation
                parcost(i,:) = mse_pso(X,Y,gamma,n_idx,parpos(i,:));
                % Update pBest
                if parcost(i) < pbestcost(i)

                    pbestpos(i,:) = parpos(i,:);
                    pbestcost(i) = parcost(i);       
                end
           end
            % Update Global Best after all particles
            [gbest_cost,I] = min(pbestcost);
            avg_cost = mean(pbestcost);
            gbestpos = pbestpos(I,:);  

            Bestcost(it) = gbest_cost; Avgcost(it) = avg_cost;

        % Display PSO convergence hostory
        if ShowIterInfo
            disp(['Iteration ' num2str(it) ': Best Cost = '...
                num2str(gbest_cost) ': Average Cost = ' num2str(avg_cost)]);
        end

    end

    % Optimum center
    Copt = gbestpos;
   
%% Training error history
    for s = 1:n
          C(n_idx,s) = Copt(1,s);
    end

    for i = 1:size(X,1)
            phi (i,n_idx) = rbf(X(i,:),Copt,gamma);
    end
    MSE(n_idx) = mse_pso(X,Y,gamma,n_idx,C(n_idx,:));
    % Display Iteration Information
            if ShowIterInfo
                disp(['Epochs ' num2str(n_idx) ': MSE = ' num2str(MSE(n_idx))]);
            end
    if (MSE(n_idx) < tol)
         fprintf('\n<----------------------------------------------->\n');
         disp(['Training error is below the specified tolerance: ' num2str(tol)]);
         break;
    end
    
    if (n_idx == size(X,1))
         fprintf('\n>--------------------------------->\n');
         fprintf('\n Maximum number of neurons reached.n');
         break;
    end
end
%% Weights

W = pinv([phi(:,1:n_idx) ones(size(phi,1),1)])*Y;

%% Writing outputs in a structure

stats = struct('gamma', gamma,'centers', C(1:n_idx,:), 'neurons',n_idx,...
    'weights', W, 'mse', MSE(1:n_idx));

%%
% Plot the Training error vs Epochs (Number of neurons)
f = figure('Units', 'centimeters', 'Position', [5 5 14 12]);
ax = axes('Parent',f);
plot(stats.mse,'LineStyle','-', 'LineWidth', 2, 'color', ...
    [0.76 0.05 0.05],'Marker', 's','MarkerEdgeColor','w',...
    'MarkerFaceColor',[0.76 0.05 0.05],'MarkerSize',8)
xlabel('Epochs', 'Fontsize',14,'FontWeight','Bold','Color','k');
ylabel('E_t_r_a_i_n','Fontsize',14,'FontWeight','Bold','Color','k');
set(ax,'FontSize',14);
exportgraphics(gcf, 'figure.png', 'Resolution', 600);

end