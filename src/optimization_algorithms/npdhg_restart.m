function [reset,lastZ,bound] = npdhg_restart(x,z,h,lastZ,bound)
%NPDHG_RESTART Test the proximal gradient mapping at the Gibbs argument.
%   Initialize lastZ and bound to [] once per solve. A restart drops
%   the preceding proximal point but carries the new bound forward.
    G = (x-z)/h;
    if isempty(bound), bound = norm(G); end
    reset = ~isempty(lastZ) && dot(G,z-lastZ)>0 && norm(G)<=bound/2;
    if reset
        bound = norm(G);
        lastZ = [];
    else
        lastZ = z;
    end
end
