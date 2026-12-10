%% Analysis Parameters an information
Day = '041823';
Record_day = "041823"

Number_max_pixels = 5000;
dist_TH = 5;  %largest distance between pixels 
corr_TH = 0.4; %correlation threshold


%% Load medfilter Data
PathName = uigetdir('C:/Users/chini.l/Desktop/calcium _image_data/041823/MatFile/Medfilter', 'Select the Medfilter folder');
Savename = uigetdir('C:/Users/chini.l/Desktop/calcium _image_data/041823/MatFile/FunSeg', 'Select the FunSeg folder');

FileNames = dir(fullfile(PathName, '*.mat'));
FileIds = find(contains({FileNames.name},Day));
nFile = length(FileIds);

MainFolder = strsplit(PathName, 'Medfilter');
MainFolder = MainFolder{1};
PathName = [PathName '/'];
for f = 1:nFile;       
    FileName = FileNames(FileIds(f)).name;
    Words = strsplit(FileName, ['_MedianFilter_' Day '_']);
    Topic = Words{1};
    Words = strsplit(Words{2}, '.');
    Cel = floor(str2double(Words{1})/1000);
    Exp = mod(str2double(Words{1}),1000);
    clc
    fprintf('Files: %d/%d /n', f, nFile);
    fprintf('/t %s', FileName);
    
    FunSegName = sprintf('%s_FunSeg_%s_%d%03d.mat',Topic, Day, Cel, Exp );
    Figure1Name = sprintf('%s_FunSeg_%s_%d%03d_%gTH.jpg',Topic, Day, Cel, Exp ,corr_TH);
    Figure2Name = sprintf('%s_ROI_FunSeg_%s_%d%03d_%gTH.jpg',Topic, Day, Cel, Exp ,corr_TH);
    if exist([MainFolder '/FunSeg/' FunSegName], 'file')
        disp('  This file already done functional segment.');
    else
%% Get the pixels with best resp 
        load([PathName FileName], 'medianfilter_I');
       
        std_resp = std(medianfilter_I(:,:,:),0,[3]); %std of each pixel in all frames
        chop_std_resp = std_resp(dist_TH+1:size(medianfilter_I,1)-dist_TH,dist_TH+1:size(medianfilter_I,2)-dist_TH);
        %imagesc(std_resp, [200 550]);colormap gray;
        oneD = reshape(chop_std_resp,[1,size(chop_std_resp,1)*size(chop_std_resp,2)]);
        TOP_pixels = maxk(oneD,Number_max_pixels); 
        row_TOP = []; col_TOP = [];
        for i = 1:length(TOP_pixels);
            [row,col] = find(std_resp == TOP_pixels(i));
            row_TOP(i) = row; col_TOP(i) = col;
        end
        raw_position = [row_TOP(:),col_TOP(:)];
        % reject adjecent pixel 
        reject_adjecentP = raw_position;
        filter_position = [];
        while size(reject_adjecentP, 1)>1;
            for i = 2:size(reject_adjecentP,1);
            X = [reject_adjecentP(1,1),reject_adjecentP(1,2);reject_adjecentP(i,1),reject_adjecentP(i,2)];
            P_d = pdist(X,'euclidean');
                if P_d <= 2*dist_TH-1;
                    reject_adjecentP(i,1) = 0;
                    reject_adjecentP(i,2) = 0;
                end
            end
            zero_P = find(reject_adjecentP(:,2)==0);
            reject_adjecentP(zero_P,:) = [];
            filter_position(end+1,:) = reject_adjecentP(1,:);
            reject_adjecentP(1,:) = [];
        end
        %filter_position(end+1,:) = reject_adjecentP(1,:);
%% ROI growing with distance and correlation between pixels 
        order = 5; 
        framelen = 13;
        %parameter for sgolayfilter
        

        ROI_cluster = [];
        %Threshold_imag_wdist = zeros(size(medianfilter_I,1),size(medianfilter_I,2));
        to_plot = zeros(size(medianfilter_I,1),size(medianfilter_I,2));

        for k = 1:size(filter_position, 1);
            %Threshold_imag_wdist = zeros(size(medianfilter_I,1),size(medianfilter_I,2));
            Pixel_choose = sgolayfilt(squeeze(medianfilter_I(filter_position(k,1),filter_position(k,2),:)),order,framelen); %choose the pixel you want to do correlation
            %Threshold_I = medianfilter_I(filter_position(k,1)-dist_TH:filter_position(k,1)+dist_TH,filter_position(k,2)-dist_TH:filter_position(k,2)+dist_TH,:);
            Threshold_I = zeros(size(medianfilter_I,1),size(medianfilter_I,2));
            for i = filter_position(k,1)-dist_TH:filter_position(k,1)+dist_TH;
                for j = filter_position(k,2)-dist_TH:filter_position(k,2)+dist_TH ;
                    pair_dist = ((filter_position(k,1)-i)^2+((filter_position(k,2)-j)^2))^(1/2);
                    filt_allpixel = sgolayfilt(squeeze(medianfilter_I(i,j,:)),order,framelen);
                    corrr = corrcoef(filt_allpixel,Pixel_choose);
                    
                    if corrr(2) < corr_TH;
                        Threshold_I(i,j,:) = 0;
                    elseif pair_dist > dist_TH;
                        Threshold_I(i,j,:) = 0;    
                    elseif corrr(2) > corr_TH;
                        Threshold_I(i,j,:) = corrr(2);

                    end
                end
            end
            %imagesc(Threshold_I);colorbar;
            to_plot(filter_position(k,1)-dist_TH:filter_position(k,1)+dist_TH,filter_position(k,2)-dist_TH:filter_position(k,2)+dist_TH) = Threshold_I(filter_position(k,1)-dist_TH:filter_position(k,1)+dist_TH,filter_position(k,2)-dist_TH:filter_position(k,2)+dist_TH);
            [p_row,p_col] = find(Threshold_I>0);
            ks = ones(size(p_row, 1), 1) * k;
            ROI_cluster = cat(1,ROI_cluster, [p_row,p_col, ks]);
        end
        
        
        imagesc(to_plot);colorbar;

        saveas(gcf,fullfile(Savename, Figure1Name),'jpg');
        close;

        color_ROI = zeros(size(medianfilter_I,1),size(medianfilter_I,2));
        for num = 1:length(filter_position);
            for i = 1:length(ROI_cluster);
                if ROI_cluster(i,3) == num;
                    color_ROI(ROI_cluster(i,1),ROI_cluster(i,2)) = num;
                end
            end
        end
        figure;
        imagesc(color_ROI);colorbar;
        cmap = lines(256);colormap lines;cmap(1,:) = 0;colormap(cmap);
        saveas(gcf,fullfile(Savename, Figure2Name),'jpg');
        close;


        save([MainFolder '/FunSeg/' FunSegName], 'ROI_cluster');
        clear medianfilter_I ROI_cluster;
    end
end
% 
% imagesc(std_resp, [200 550]);colormap gray;
% hold on;
% imagesc(color_ROI);%colorbar;
% 
% 
% 
% cmap = rand(256,3);cmap(1,:) = 1;colormap(cmap);
% 
% 
% imshow(mat2gray(std_resp),[0.05,0.4],'InitialMagnification', 400);
% 
% hold on;
% 
% 
% h = imshow(ind2rgb(color_ROI,cmap),'InitialMagnification', 400);
% 
% hold off;
% alphadata = zeros(length(color_ROI));
% alphadata(find(color_ROI>0.1)) = 0.4;
% 
% set(h, 'AlphaData',alphadata)

 B = zeros(94,94);
 for i = 1:61;
     B(filter_position(i,1),filter_position(i,2)) = 1;
 end