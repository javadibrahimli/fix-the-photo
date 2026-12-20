#import <CoreImage/CoreImage.h>
#import <Vision/Vision.h>
#define POINT(p) [CIVector vectorWithX:r.p.x * w Y:r.p.y * h]
int main() {
  @autoreleasepool {
    CIContext *ctx = [CIContext contextWithOptions:@{
      kCIContextUseSoftwareRenderer : @YES
    }];
    NSArray *paths = [[NSString stringWithContentsOfFile:@"benchmark/sample.txt"
                                                encoding:NSUTF8StringEncoding
                                                   error:nil]
        componentsSeparatedByString:@"\n"];
    puts("index,method,repeat,ms,found,x1,y1,x2,y2,x3,y3,x4,y4");
    for (int i = -1; i < 100; i++)
      @autoreleasepool {
        NSString *path = paths[MAX(i, 0)];
        CGImageSourceRef src = CGImageSourceCreateWithURL(
            (__bridge CFURLRef)[NSURL fileURLWithPath:path], NULL);
        CGImageRef img = CGImageSourceCreateImageAtIndex(
            src, 0, (__bridge CFDictionaryRef) @{
              (__bridge NSString *)kCGImageSourceShouldCacheImmediately : @YES
            });
        CGFloat w = CGImageGetWidth(img), h = CGImageGetHeight(img);
        for (int j = 0; j < (i < 0 ? 1 : 3); j++)
          for (int k = 0; k < 2; k++)
            @autoreleasepool {
              BOOL doc = (i + k) % 2 == 0;
              double start = NSProcessInfo.processInfo.systemUptime;
              VNRequest *req =
                  doc ? (VNRequest *)[VNDetectDocumentSegmentationRequest new]
                      : [VNDetectRectanglesRequest new];
              NSError *err = nil;
              if (![[[VNImageRequestHandler alloc] initWithCGImage:img
                                                           options:@{}]
                      performRequests:@[ req ]
                                error:&err]) {
                NSLog(@"%@", err);
                return 1;
              }
              VNRectangleObservation *r = req.results.firstObject;
              BOOL ok = NO;
              if (r) {
                CIImage *out = [[CIImage imageWithCGImage:img]
                    imageByApplyingFilter:@"CIPerspectiveCorrection"
                      withInputParameters:@{
                        @"inputTopLeft" : POINT(topLeft),
                        @"inputTopRight" : POINT(topRight),
                        @"inputBottomRight" : POINT(bottomRight),
                        @"inputBottomLeft" : POINT(bottomLeft)
                      }];
                CGImageRef result = [ctx createCGImage:out fromRect:out.extent];
                ok = result != NULL;
                CGImageRelease(result);
              }
              double ms =
                  1000 * (NSProcessInfo.processInfo.systemUptime - start);
              if (i >= 0)
                printf("%s,%s,%d,%.3f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%."
                       "3f\n",
                       path.lastPathComponent.stringByDeletingPathExtension
                           .UTF8String,
                       doc ? "document" : "rectangle", j, ms, ok,
                       r.topLeft.x * w, (1 - r.topLeft.y) * h, r.topRight.x * w,
                       (1 - r.topRight.y) * h, r.bottomRight.x * w,
                       (1 - r.bottomRight.y) * h, r.bottomLeft.x * w,
                       (1 - r.bottomLeft.y) * h);
            }
        CFRelease(src);
        CGImageRelease(img);
        fflush(stdout);
      }
  }
}
