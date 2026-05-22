"""SegmentationNN"""
import torch
import torch.nn as nn

class ConvLayer(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.activation = nn.ReLU()
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x

class TransferLearningEncoder(nn.Module):
    def __init__(self, basemodel):
        super().__init__()
        # basemodel deve ser models.mobilenet_v2(weights=...)
        base = basemodel.features
        
        # Mapeamento de estágios para manter resoluções consistentes (H/2, H/4, H/8, H/16, H/32)
        self.stage1 = base[0:2]   # Conv2d + Bottleneck 1 -> Saída: 120x120 (32 p/ 16 canais)
        self.stage2 = base[2:4]   # Bottleneck 2 e 3     -> Saída: 60x60  (24 canais)
        self.stage3 = base[4:7]   # Bottleneck 4 a 6     -> Saída: 30x30  (32 canais)
        self.stage4 = base[7:14]  # Bottleneck 7 a 13    -> Saída: 15x15  (96 canais)
        self.stage5 = base[14:18] # Bottleneck 14 a 17   -> Saída: 8x8    (320 canais)
        
        # Congelamento dos pesos (Transfer Learning)
        for param in self.parameters():
            param.requires_grad = False
            
        # Unfreezing dos estágios superiores para Fine-tuning

    def forward(self, x):
        output = {"x_0": x} # Input 3x240x240

        x = self.stage1(x)
        output["x_1"] = x  #16x 120x120
        
        x = self.stage2(x)
        output["x_2"] = x  #24x 60x60
        
        x = self.stage3(x)
        output["x_3"] = x  # 32x 30x30
        
        x = self.stage4(x)
        output["x_4"] = x  # 96x 15x15
        
        x = self.stage5(x) #320x 8x8
        
        return x, output
     

class SegmentationNN(nn.Module):

    def __init__(self, num_classes=23, hp=None):
        super().__init__()
        self.hp = hp
        in_channel = hp["in_channel"]
        self.number_conv_contractpath = hp["contractpath"]
        self.skip = hp["skip"]
        self.transfer = hp["transfer"]
        if self.transfer ==1:
             self.basemodel = hp["basemodel"]
        else:
             self.basemodel = None
        ########################################################################
        #                             YOUR CODE                                #
        ########################################################################
        #Here will be defined our model structure
        if not self.transfer:
            self.encoder = nn.ModuleDict({"convdown0":ConvLayer(in_channels=in_channel, kernel_size=3, stride=1, padding="same", out_channels=2),
                            "max0":
                            nn.MaxPool2d(kernel_size=2)})
            out_channel = 2

            for i in range(1,self.number_conv_contractpath):
                            self.encoder[f"convdown{i}"] = ConvLayer(in_channels=out_channel, kernel_size=3, stride=1, padding="same", out_channels=out_channel*2)
                            out_channel = 2*out_channel

                            self.encoder[f"max{i}"] = nn.MaxPool2d(kernel_size=2)
        else:
            self.encoder = TransferLearningEncoder(self.basemodel)
            out_channel = 320
            encoder_dims = [3,16,24,32,96]
            
            
        self.decoder = nn.ModuleDict({})
    #The "down" path is now completed
    
        self.decoder["conv1x1"] = nn.Sequential(nn.Conv2d(in_channels=out_channel, kernel_size=1, stride=1, padding="same", out_channels=out_channel),nn.ReLU())
    
    
    #Possibilitating better abstraction
        self.decoder[f"upsample{self.number_conv_contractpath-1}"] = nn.Sequential(
            nn.Upsample(size=(15, 15), mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels=out_channel, out_channels=out_channel // 2, kernel_size=1), # Ajuste linear
            nn.ReLU())
        
        out_channel = out_channel//2
        
        self.decoder[f"convup{self.number_conv_contractpath-1}"] = ConvLayer(in_channels= out_channel+(encoder_dims[self.number_conv_contractpath-1]*self.skip), kernel_size=3, padding="same", out_channels=out_channel)
        for i in range(self.number_conv_contractpath - 2, -1, -1):

            self.decoder[f"upsample{i}"] = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels=out_channel, out_channels=out_channel // 2, kernel_size=1), # Ajuste linear
            nn.ReLU())
            out_channel = out_channel // 2
            self.decoder[f"convup{i}"] = ConvLayer(in_channels=out_channel+(encoder_dims[i]*self.skip), out_channels=out_channel, kernel_size=3)
                    #Now, to project to the number of classes we want:
        self.decoder["final_projection"] = nn.Conv2d(
            in_channels=out_channel, 
            out_channels=num_classes, # Aqui entram os 23
            kernel_size=1
            ,stride=1
        )
                    
            


    def forward(self, x):
        """
        Forward pass of the convolutional neural network. Should not be called
        manually but by calling a model instance directly.

        Inputs:
        - x: PyTorch input Variable
        """
        outputs = {}
        ########################################################################
        #                             YOUR CODE                                #  
        ########################################################################
        if not self.transfer:
            for i in range(self.number_conv_contractpath):
                #descent
                x = self.encoder[f"convdown{i}"](x)
                outputs[f"x_{i}"]= x
                x = self.encoder[f"max{i}"](x)
        else:
            x,outputs = self.encoder.forward(x=x)
        x = self.decoder["conv1x1"](x)
        #ascent
        for i in range(self.number_conv_contractpath-1,-1,-1):
            if self.skip:
                x = self.decoder[f"upsample{i}"](x)
                x = torch.cat((x,outputs[f"x_{i}"]),dim=1)
                x = self.decoder[f"convup{i}"](x)
            else: 
                x = self.decoder[f"upsample{i}"](x)
                x = self.decoder[f"convup{i}"](x)
        x=self.decoder["final_projection"](x)

        

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

        return x

    # @property
    # def is_cuda(self):
    #     """
    #     Check if model parameters are allocated on the GPU.
    #     """
    #     return next(self.parameters()).is_cuda

    def save(self, path):
        """
        Save model with its parameters to the given path. Conventionally the
        path should end with "*.model".

        Inputs:
        - path: path string
        """
        print('Saving model... %s' % path)
        torch.save(self, path)

        
class DummySegmentationModel(nn.Module):

    def __init__(self, target_image):
        super().__init__()
        def _to_one_hot(y, num_classes):
            scatter_dim = len(y.size())
            y_tensor = y.view(*y.size(), -1)
            zeros = torch.zeros(*y.size(), num_classes, dtype=y.dtype)

            return zeros.scatter(scatter_dim, y_tensor, 1)

        target_image[target_image == -1] = 1

        self.prediction = _to_one_hot(target_image, 23).permute(2, 0, 1).unsqueeze(0)

    def forward(self, x):
        return self.prediction.float()
    

if __name__ == "__main__":

    from torchinfo import summary
    summary(SegmentationNN(), (1, 3, 240, 240), device="cpu")